"""Batch audit pipeline (post-call mode) with completeness, idempotency and order-invariance.

* Completeness: every input line yields exactly one verdict (valid -> audited, malformed ->
  UNPARSEABLE, engine crash -> ERROR). Identical re-sent records collapse into one verdict.
* Order invariance: valid calls are audited in (started_at, call_id) order regardless of file
  order, so the cross-call frequency cap gives the same answer for any permutation of the input.
* Horizontal scale: ``audit_partitioned`` shards by ``borrower_id`` (NOT call_id - the frequency cap
  is per-borrower state) and merges deterministically; any worker count yields identical verdicts.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from voxguard.canonical import fingerprint
from voxguard.engine.session import AuditEngine
from voxguard.ingest.jsonl import ParsedLine
from voxguard.schemas import CallRecord, CallVerdict, VerdictStatus

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AuditResult:
    verdicts: list[CallVerdict]  # sorted by call_id
    n_records: int  # parsed lines (non-blank)
    n_duplicates: int  # identical re-sent records collapsed
    latencies_s: list[float] = field(default_factory=list)  # per audited call, processing order

    def count(self, status: VerdictStatus) -> int:
        return sum(1 for v in self.verdicts if v.status is status)


def _plan(parsed: Iterable[ParsedLine]) -> tuple[list[CallRecord], list[tuple[str, str]], int, int]:
    """Split lines into unique valid records and (call_id, error) pairs for rejected lines."""
    records: dict[str, CallRecord] = {}
    record_fp: dict[str, str] = {}
    rejected: list[tuple[int, str, str]] = []
    duplicates = 0
    n = 0
    for p in parsed:
        n += 1
        if p.record is None:
            rejected.append((p.line_no, p.call_id, p.error or "unparseable"))
            continue
        fp = fingerprint(p.record.model_dump(mode="json"))
        prev = record_fp.get(p.record.call_id)
        if prev is None:
            records[p.record.call_id] = p.record
            record_fp[p.record.call_id] = fp
        elif prev == fp:
            duplicates += 1
        else:
            rejected.append((p.line_no, f"{p.record.call_id}#line{p.line_no:06d}", "conflicting duplicate call_id"))
    taken = set(records)
    unparseable: list[tuple[str, str]] = []
    for line_no, call_id, error in rejected:
        cid = call_id if call_id not in taken else f"{call_id}#line{line_no:06d}"
        taken.add(cid)
        unparseable.append((cid, error))
    ordered = sorted(records.values(), key=lambda r: (r.started_at, r.call_id))
    return ordered, unparseable, duplicates, n


def audit_records(
    engine: AuditEngine,
    records: Iterable[CallRecord],
    *,
    timer: Callable[[], float] = time.perf_counter,
) -> tuple[list[CallVerdict], list[float]]:
    """Audit already-ordered records; exceptions become ERROR verdicts (fail closed)."""
    verdicts: list[CallVerdict] = []
    latencies: list[float] = []
    for record in records:
        t0 = timer()
        try:
            verdict = engine.audit(record)
        except Exception as exc:
            logger.exception("engine failure on call %s", record.call_id)
            verdict = engine.error_verdict(record.call_id, exc)
        latencies.append(timer() - t0)
        verdicts.append(verdict)
    return verdicts, latencies


def audit_lines(engine: AuditEngine, parsed: Iterable[ParsedLine]) -> AuditResult:
    ordered, unparseable, duplicates, n = _plan(parsed)
    verdicts, latencies = audit_records(engine, ordered)
    verdicts.extend(engine.unparseable(cid, err) for cid, err in unparseable)
    verdicts.sort(key=lambda v: v.call_id)
    return AuditResult(verdicts, n, duplicates, latencies)


# ---- partitioned (multi-process) mode -------------------------------------------------------
def partition_of(borrower_id: str, n_partitions: int) -> int:
    """Stable partition (sha1, not hash(): Python's str hash is salted per process)."""
    return int.from_bytes(hashlib.sha1(borrower_id.encode("utf-8")).digest()[:8], "big") % n_partitions


EngineFactory = Callable[[], AuditEngine]


def _worker(factory: EngineFactory, records: list[CallRecord]) -> tuple[list[CallVerdict], list[float]]:
    return audit_records(factory(), records)


def audit_partitioned(
    factory: EngineFactory, parsed: Iterable[ParsedLine], workers: int
) -> AuditResult:
    """Shard by borrower across processes. ``factory`` must be picklable (a module-level callable
    or ``functools.partial``) and build an engine with identical configuration in every worker."""
    ordered, unparseable, duplicates, n = _plan(parsed)
    shards: list[list[CallRecord]] = [[] for _ in range(max(1, workers))]
    for r in ordered:  # each shard stays in (started_at, call_id) order
        shards[partition_of(r.borrower_id, len(shards))].append(r)
    verdicts: list[CallVerdict] = []
    latencies: list[float] = []
    if workers <= 1:
        v, lat = _worker(factory, ordered)
        verdicts.extend(v)
        latencies.extend(lat)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for v, lat in pool.map(_worker, [factory] * len(shards), shards):
                verdicts.extend(v)
                latencies.extend(lat)
    engine = factory() if unparseable else None
    if engine is not None:
        verdicts.extend(engine.unparseable(cid, err) for cid, err in unparseable)
    verdicts.sort(key=lambda v: v.call_id)
    return AuditResult(verdicts, n, duplicates, latencies)


def write_verdicts(verdicts: Iterable[CallVerdict], path: str | Path) -> Path:
    """One canonical JSON verdict per line, sorted by call_id -> byte-identical across runs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [v.canonical_json() for v in sorted(verdicts, key=lambda v: v.call_id)]
    p.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    return p

"""INVARIANT - determinism: the same input always produces byte-identical verdicts.

Also: input order, Python's hash seed and the number of worker processes do not change verdicts.
"""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
import textwrap
from functools import partial

import pytest

from voxguard.engine import audit_lines, audit_partitioned
from voxguard.engine.factory import EngineSpec
from voxguard.ingest.jsonl import parse_lines

from ..conftest import DEFAULT_POLICIES, REPO_ROOT
from ..helpers import FakeScorer, by_id, corpus, dataset_lines, engine_for


def _canonical(verdicts) -> str:
    return "".join(v.canonical_json() + "\n" for v in verdicts)


def test_same_input_gives_byte_identical_verdicts(tmp_path):
    ds = corpus()
    lines = dataset_lines(ds, tmp_path)
    a = _canonical(audit_lines(engine_for(ds, FakeScorer(3)), parse_lines(lines)).verdicts)
    b = _canonical(audit_lines(engine_for(ds, FakeScorer(3)), parse_lines(lines)).verdicts)
    assert hashlib.sha256(a.encode()).hexdigest() == hashlib.sha256(b.encode()).hexdigest()


def test_input_order_does_not_change_verdicts(tmp_path):
    """Frequency-cap state depends on call order; the pipeline canonicalises it (started_at, call_id)."""
    ds = corpus()
    lines = dataset_lines(ds, tmp_path)
    shuffled = lines[:]
    random.Random(5).shuffle(shuffled)
    base = by_id(audit_lines(engine_for(ds), parse_lines(lines)).verdicts)
    perm = by_id(audit_lines(engine_for(ds), parse_lines(shuffled)).verdicts)
    # synthetic ids of unparseable non-JSON lines encode the line number, everything else must match
    def stable(k: str) -> bool:
        return not k.startswith("line-") and "#line" not in k

    keys = {k for k in base if stable(k)}
    assert keys == {k for k in perm if stable(k)}
    for k in sorted(keys):
        assert base[k].canonical_json() == perm[k].canonical_json(), k


_HASHSEED_SCRIPT = textwrap.dedent(
    """
    import hashlib, sys
    from tests.helpers import corpus, engine_for, FakeScorer
    from voxguard.engine import audit_lines
    from voxguard.ingest.jsonl import parse_lines
    ds = corpus(seed=5, n_calls=80)
    lines = [c.model_dump_json() for c in ds.calls]
    res = audit_lines(engine_for(ds, FakeScorer(1)), parse_lines(lines))
    blob = "".join(v.canonical_json() + "\\n" for v in res.verdicts)
    print(hashlib.sha256(blob.encode()).hexdigest())
    """
)


@pytest.mark.slow
def test_python_hash_seed_does_not_change_verdicts():
    digests = set()
    for seed in ("0", "1", "987654"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, "-c", _HASHSEED_SCRIPT],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300, check=True,
        )
        digests.add(out.stdout.strip().splitlines()[-1])
    assert len(digests) == 1, digests


@pytest.mark.slow
def test_worker_count_does_not_change_verdicts(tmp_path):
    """Sharding by borrower keeps per-borrower state (frequency cap) on one worker."""
    ds = corpus()
    lines = dataset_lines(ds, tmp_path)
    ledger_path = ds.ledger.write_json(tmp_path / "ledger.json")
    factory = partial(EngineSpec(str(DEFAULT_POLICIES), str(ledger_path)))
    one = audit_partitioned(factory, parse_lines(lines), workers=1)
    many = audit_partitioned(factory, parse_lines(lines), workers=3)
    assert _canonical(one.verdicts) == _canonical(many.verdicts)

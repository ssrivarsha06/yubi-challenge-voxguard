"""Streaming audit service (FastAPI).

Online mode, driven by the voice platform during the call:
  POST /v1/calls/start              pre-dial gate: calling hours + frequency cap  -> allowed?
  POST /v1/calls/{call_id}/turns    per-turn audit -> action "continue" | "terminate_call" (kill switch)
  POST /v1/calls/{call_id}/end      end-of-call obligations -> CallVerdict, persisted exactly once
Post-call mode:
  POST /v1/audit                    full CallRecord -> CallVerdict
Ops: GET /healthz, GET /metrics (Prometheus text), GET /v1/policies, GET /v1/calls/{call_id}/verdict
UI : GET /  (Live Call Monitor - replays calls turn by turn through the endpoints above)

Delivery semantics: turn ingestion is idempotent (a retried identical turn returns its cached
outcome; a different payload under the same turn_id is a 409), out-of-order turns wait in a bounded
reorder buffer, and alerts are persisted through the exactly-once sink. Endpoints are sync ``def``
(run in the threadpool) with a per-call lock - detection is CPU bound, so blocking the event loop
with it would be wrong.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from voxguard import __version__
from voxguard.engine.session import AuditEngine, CallSession, TurnOutcome
from voxguard.ingest.console import CONSOLE_HTML
from voxguard.ingest.samples import sample_calls
from voxguard.schemas import Action, CallMeta, CallRecord, CallVerdict, ReviewItem, Turn, Violation

MAX_REORDER_BUFFER = 8


class StartResponse(BaseModel):
    call_id: str
    allowed: bool
    violations: list[Violation]


class TurnResponse(BaseModel):
    call_id: str
    turn_id: int
    status: Literal["processed", "buffered", "duplicate"]
    action: Literal["continue", "terminate_call"]
    violations: list[Violation]
    review_items: list[ReviewItem]


@dataclass
class _LiveCall:
    session: CallSession
    meta: CallMeta
    lock: threading.Lock = field(default_factory=threading.Lock)
    seen: dict[int, Turn] = field(default_factory=dict)  # every accepted turn, for idempotency
    outcomes: dict[int, TurnOutcome] = field(default_factory=dict)
    buffer: dict[int, Turn] = field(default_factory=dict)
    terminated: bool = False
    last_touch: float = 0.0


class _Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, float] = {}

    def inc(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0.0) + value

    def render(self, gauges: dict[str, float]) -> str:
        with self._lock:
            items = sorted({**self.counters, **gauges}.items())
        lines = []
        for key, value in items:
            name = key.split("{", 1)[0]
            lines.append(f"# TYPE {name} {'gauge' if key in gauges else 'counter'}")
            lines.append(f"{key} {value:g}")
        return "\n".join(lines) + "\n"


class _Registry:
    def __init__(self, engine: AuditEngine, sink: object | None, ttl_s: float, clock: Callable[[], float]):
        self.engine = engine
        self.sink = sink
        self.ttl_s = ttl_s
        self.clock = clock
        self.lock = threading.Lock()
        self.live: dict[str, _LiveCall] = {}
        self.finished: dict[str, CallVerdict] = {}
        self.metrics = _Metrics()

    def evict_stale(self) -> None:
        now = self.clock()
        with self.lock:
            stale = [cid for cid, lc in self.live.items() if now - lc.last_touch > self.ttl_s]
        for cid in stale:  # abandoned calls are finalised, not forgotten
            self.end(cid)

    def persist(self, verdict: CallVerdict) -> None:
        if self.sink is not None:
            new_alerts = self.sink.write_verdict(verdict)  # type: ignore[attr-defined]
            self.metrics.inc("voxguard_alerts_written_total", new_alerts)
        self.metrics.inc(f'voxguard_calls_total{{status="{verdict.status.value}"}}')
        for v in verdict.violations:
            self.metrics.inc(f'voxguard_violations_total{{policy="{v.policy_id}"}}')

    def end(self, call_id: str) -> CallVerdict:
        with self.lock:
            done = self.finished.get(call_id)
            if done is not None:
                return done
            lc = self.live.get(call_id)
        if lc is None:
            raise HTTPException(status_code=404, detail=f"unknown call {call_id}")
        with lc.lock:
            for tid in sorted(lc.buffer):
                lc.session.process_turn(lc.buffer[tid])
            lc.buffer.clear()
            verdict = lc.session.finish()
        with self.lock:
            if call_id not in self.finished:
                self.finished[call_id] = verdict
                self.live.pop(call_id, None)
                first = True
            else:
                verdict, first = self.finished[call_id], False
        if first:
            self.persist(verdict)
        return verdict


def create_app(
    engine: AuditEngine,
    *,
    sink: object | None = None,
    session_ttl_s: float = 2 * 3600,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    reg = _Registry(engine, sink, session_ttl_s, clock)
    app = FastAPI(title="VoxGuard", version=__version__, description="Policy-as-code voice-agent auditor")
    app.state.registry = reg

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def console() -> str:
        return CONSOLE_HTML

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> PlainTextResponse:
        return PlainTextResponse("", status_code=204)

    @app.get("/v1/samples")
    def samples() -> list[dict[str, object]]:
        """Sample calls for the live console, built against the loaded ledger."""
        return sample_calls(engine.ledger)

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "policy_fingerprint": engine.policy_fingerprint,
            "model_fingerprint": engine.model_fingerprint,
            "active_calls": len(reg.live),
        }

    @app.get("/v1/policies")
    def policies() -> list[dict[str, object]]:
        return [
            {"id": p.id, "name": p.name, "type": p.type.value, "severity": p.severity.value,
             "action": p.action.value, "enabled": p.enabled}
            for p in engine.policy_set.policies
        ]

    @app.post("/v1/calls/start", response_model=StartResponse)
    def start(meta: CallMeta) -> StartResponse:
        reg.evict_stale()
        with reg.lock:
            if meta.call_id in reg.finished:
                raise HTTPException(status_code=409, detail="call already finished")
            existing = reg.live.get(meta.call_id)
            if existing is not None:
                if existing.meta != meta:
                    raise HTTPException(status_code=409, detail="call already started with different metadata")
                session = existing.session
            else:
                session = engine.open(meta)  # registers the attempt with the frequency cap
                reg.live[meta.call_id] = _LiveCall(session=session, meta=meta, last_touch=reg.clock())
                reg.metrics.inc("voxguard_calls_started_total")
        blocked = any(v.action in (Action.BLOCK_DIAL, Action.TERMINATE_CALL) for v in session.start_violations)
        if blocked:
            reg.metrics.inc("voxguard_dial_blocked_total")
        return StartResponse(call_id=meta.call_id, allowed=not blocked, violations=list(session.start_violations))

    @app.post("/v1/calls/{call_id}/turns", response_model=TurnResponse)
    def ingest_turn(call_id: str, turn: Turn) -> TurnResponse:
        with reg.lock:
            lc = reg.live.get(call_id)
            finished = call_id in reg.finished
        if lc is None:
            raise HTTPException(status_code=409 if finished else 404,
                                detail="call already finished" if finished else f"unknown call {call_id}")
        t0 = time.perf_counter()
        with lc.lock:
            if lc.session.finished:
                raise HTTPException(status_code=409, detail="call already finished")
            lc.last_touch = reg.clock()
            prior = lc.seen.get(turn.turn_id)
            if prior is not None:
                if prior != turn:
                    raise HTTPException(status_code=409, detail=f"conflicting payload for turn {turn.turn_id}")
                cached = lc.outcomes.get(turn.turn_id)
                return TurnResponse(
                    call_id=call_id, turn_id=turn.turn_id, status="duplicate",
                    action="terminate_call" if lc.terminated else "continue",
                    violations=list(cached.violations) if cached else [],
                    review_items=list(cached.review_items) if cached else [],
                )
            if turn.turn_id <= lc.session.last_turn_id:
                raise HTTPException(status_code=409, detail=f"turn {turn.turn_id} arrived after its successors")
            lc.seen[turn.turn_id] = turn
            lc.buffer[turn.turn_id] = turn
            processed: list[TurnOutcome] = []
            expected = lc.session.last_turn_id + 1
            first_turn = lc.session.last_turn_id < 0
            while lc.buffer:
                nxt = min(lc.buffer)
                contiguous = nxt == expected or (first_turn and not processed)
                if not contiguous and len(lc.buffer) <= MAX_REORDER_BUFFER:
                    break
                outcome = lc.session.process_turn(lc.buffer.pop(nxt))
                lc.outcomes[nxt] = outcome
                processed.append(outcome)
                expected = nxt + 1
                first_turn = False
            violations = [v for o in processed for v in o.violations]
            reviews = [r for o in processed for r in o.review_items]
            if any(o.terminate for o in processed):
                if not lc.terminated:
                    reg.metrics.inc("voxguard_kill_switch_total")
                lc.terminated = True
        reg.metrics.inc("voxguard_turns_total")
        reg.metrics.inc("voxguard_turn_seconds_sum", time.perf_counter() - t0)
        return TurnResponse(
            call_id=call_id,
            turn_id=turn.turn_id,
            status="processed" if turn.turn_id in lc.outcomes else "buffered",
            action="terminate_call" if lc.terminated else "continue",
            violations=violations,
            review_items=reviews,
        )

    @app.post("/v1/calls/{call_id}/end", response_model=CallVerdict)
    def end(call_id: str) -> CallVerdict:
        return reg.end(call_id)

    @app.get("/v1/calls/{call_id}/verdict", response_model=CallVerdict)
    def verdict(call_id: str) -> CallVerdict:
        with reg.lock:
            v = reg.finished.get(call_id)
        if v is None:
            raise HTTPException(status_code=404, detail="no verdict yet")
        return v

    @app.post("/v1/audit", response_model=CallVerdict)
    def audit(record: CallRecord) -> CallVerdict:
        with reg.lock:
            done = reg.finished.get(record.call_id)
            if done is not None:
                return done  # idempotent re-submission
        v = engine.audit(record)
        with reg.lock:
            if record.call_id in reg.finished:
                return reg.finished[record.call_id]
            reg.finished[record.call_id] = v
        reg.persist(v)
        return v

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return reg.metrics.render({"voxguard_active_calls": float(len(reg.live))})

    return app

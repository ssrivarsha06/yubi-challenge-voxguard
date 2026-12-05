"""Latency / throughput benchmarks (``pytest -m bench``).

Requirement: 100,000 calls/day inside the 11-hour calling window = 2.53 calls/s sustained.
We assert >= 10x that on ONE core with the real calibrated model, plus per-turn latency bounds for
the streaming kill switch. Thresholds are deliberately loose (CI machines vary); the measured numbers
are reported by ``voxguard demo``.
"""

from __future__ import annotations

import time

import pytest

from voxguard.datagen import TRAIN_FAMILIES
from voxguard.engine import audit_lines
from voxguard.engine.canonicalize import canonical_turns
from voxguard.ingest.jsonl import parse_lines
from voxguard.metrics import latency_summary
from voxguard.ml import TurnClassifier

from ..helpers import corpus, engine_for

REQUIRED_CALLS_PER_S = 100_000 / (11 * 3600)

pytestmark = pytest.mark.bench


@pytest.fixture(scope="module")
def scorer():
    train = corpus(seed=101, n_calls=400, families=TRAIN_FAMILIES, corrupt_rate=0.0, adversarial_rate=0.25)
    return TurnClassifier.train(train.turn_examples, seed=0)


def test_batch_throughput_is_10x_the_requirement(scorer):
    ds = corpus(seed=202, n_calls=400)
    lines = [c.model_dump_json() for c in ds.calls]
    engine = engine_for(ds, scorer=scorer)
    t0 = time.perf_counter()
    res = audit_lines(engine, parse_lines(lines))
    wall = time.perf_counter() - t0
    calls_per_s = len(res.latencies_s) / wall
    summary = latency_summary(res.latencies_s)
    print(f"\nbatch: {calls_per_s:.1f} calls/s ({calls_per_s / REQUIRED_CALLS_PER_S:.0f}x requirement); {summary}")
    assert calls_per_s >= 10 * REQUIRED_CALLS_PER_S
    assert summary["p99_ms"] < 500


def test_streaming_turn_latency(scorer):
    ds = corpus(seed=202, n_calls=120)
    engine = engine_for(ds, scorer=scorer)
    per_turn: list[float] = []
    for call in ds.calls:
        turns, warnings = canonical_turns(call)
        session = engine.open(call, warnings=warnings)
        for t in turns:
            t0 = time.perf_counter()
            session.process_turn(t)
            per_turn.append(time.perf_counter() - t0)
        session.finish()
    summary = latency_summary(per_turn)
    print(f"\nper-turn: {summary}")
    assert summary["p99_ms"] < 60, "kill-switch decision must be well inside a conversational turn gap"

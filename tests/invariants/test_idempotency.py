"""INVARIANT - idempotency / exactly-once alerting.

Replaying the same stream (batch file, retried API turns, re-sent verdicts) never creates a
duplicate alert and never changes a verdict.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from voxguard.engine import audit_lines
from voxguard.ingest.api import create_app
from voxguard.ingest.jsonl import parse_lines
from voxguard.schemas import CallRecord
from voxguard.sink import AlertSink

from ..helpers import FakeScorer, corpus, dataset_lines, engine_for, violation_keys


def test_sink_replay_inserts_zero_new_alerts(tmp_path):
    ds = corpus()
    res = audit_lines(engine_for(ds, FakeScorer(1)), parse_lines(dataset_lines(ds, tmp_path)))
    expected = sum(len(v.violations) for v in res.verdicts)
    assert expected > 0
    with AlertSink(tmp_path / "alerts.db") as sink:
        first = sum(sink.write_verdict(v) for v in res.verdicts)
        second = sum(sink.write_verdict(v) for v in res.verdicts)
        assert first == expected
        assert second == 0
        assert sink.count_alerts() == expected
        assert sink.count_verdicts() == len(res.verdicts)
        assert sink.conflicts == 0


def test_reaudit_with_the_same_engine_is_stable():
    """Frequency-cap ordinals are memoised per call_id, so re-auditing never inflates counts."""
    ds = corpus()
    engine = engine_for(ds)
    calls = sorted(ds.calls, key=lambda c: (c.started_at, c.call_id))
    first = [engine.audit(c).canonical_json() for c in calls]
    second = [engine.audit(c).canonical_json() for c in calls]
    assert first == second


def test_duplicated_turns_do_not_change_violations():
    ds = corpus()
    for call in ds.calls[:60]:
        doubled = CallRecord.model_validate({**call.model_dump(), "turns": [*call.turns, *call.turns]})
        a = engine_for(ds).audit(call)
        b = engine_for(ds).audit(doubled)
        assert violation_keys(a) == violation_keys(b), call.call_id
        assert a.status == b.status


def _stream(client: TestClient, call: CallRecord) -> list[dict]:
    meta = call.model_dump(mode="json", exclude={"turns"})
    assert client.post("/v1/calls/start", json=meta).status_code == 200
    return [
        client.post(f"/v1/calls/{call.call_id}/turns", json=t.model_dump(mode="json")).json()
        for t in sorted(call.turns, key=lambda t: t.turn_id)
    ]


def test_api_replay_of_turns_and_end_is_idempotent(tmp_path):
    ds = corpus()
    calls = [c for c in ds.calls if c.turns][:25]
    sink = AlertSink(tmp_path / "api.db")
    client = TestClient(create_app(engine_for(ds), sink=sink))
    verdicts = {}
    for call in calls:
        first = _stream(client, call)
        replay = [
            client.post(f"/v1/calls/{call.call_id}/turns", json=t.model_dump(mode="json")).json()
            for t in sorted(call.turns, key=lambda t: t.turn_id)
        ]
        assert all(r["status"] == "duplicate" for r in replay)
        assert [r["violations"] for r in replay] == [r["violations"] for r in first]
        v1 = client.post(f"/v1/calls/{call.call_id}/end").json()
        v2 = client.post(f"/v1/calls/{call.call_id}/end").json()
        assert v1 == v2
        verdicts[call.call_id] = v1
    assert sink.count_alerts() == sum(len(v["violations"]) for v in verdicts.values())
    # a conflicting payload under an already-used turn_id is rejected, not merged
    call = calls[0]
    t0 = call.turns[0].model_dump(mode="json")
    assert client.post(f"/v1/calls/{call.call_id}/turns", json={**t0, "text": "tampered"}).status_code == 409

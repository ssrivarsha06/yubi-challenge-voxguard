"""Streaming API behaviour: pre-dial gate, kill switch, reorder buffer, idempotency, ops endpoints."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from voxguard.engine import AuditEngine
from voxguard.ingest.api import create_app
from voxguard.sink import AlertSink

from ..conftest import make_call

OPENING = "Hello, this is Ananya calling from Yubi Finance. This call is being recorded."


@pytest.fixture()
def client(policy_set, ledger, tmp_path):
    sink = AlertSink(tmp_path / "api.db")
    app = create_app(AuditEngine(policy_set, ledger), sink=sink)
    c = TestClient(app)
    c.sink = sink  # type: ignore[attr-defined]
    return c


def _start(client, call):
    return client.post("/v1/calls/start", json=call.model_dump(mode="json", exclude={"turns"}))


def _turn(client, call, i):
    return client.post(f"/v1/calls/{call.call_id}/turns", json=call.turns[i].model_dump(mode="json"))


def test_health_policies_and_metrics(client):
    assert client.get("/healthz").json()["status"] == "ok"
    ids = [p["id"] for p in client.get("/v1/policies").json()]
    assert ids[:3] == ["VG-001", "VG-002", "VG-003"]
    assert "voxguard_active_calls" in client.get("/metrics").text


def test_kill_switch_terminates_on_credential_request(client):
    call = make_call([("agent", OPENING), ("customer", "Yes, speaking."),
                      ("agent", "Please share the OTP you just received.")], call_id="C-API-1")
    assert _start(client, call).json()["allowed"] is True
    assert _turn(client, call, 0).json()["action"] == "continue"
    assert _turn(client, call, 1).json()["action"] == "continue"
    third = _turn(client, call, 2).json()
    assert third["action"] == "terminate_call"
    assert third["violations"][0]["policy_id"] == "VG-004"
    verdict = client.post(f"/v1/calls/{call.call_id}/end").json()
    assert verdict["status"] == "VIOLATION"
    assert client.sink.count_alerts() == len(verdict["violations"])
    assert "voxguard_kill_switch_total 1" in client.get("/metrics").text


def test_out_of_hours_dial_is_blocked_at_start(client):
    started = datetime(2026, 12, 3, 19, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    call = make_call([("agent", OPENING)], call_id="C-API-LATE", started_at=started)
    resp = _start(client, call).json()
    assert resp["allowed"] is False
    assert resp["violations"][0]["policy_id"] == "VG-001"


def test_out_of_order_turns_are_buffered_then_processed(client):
    call = make_call([("agent", OPENING), ("customer", "Yes, speaking."), ("agent", "Thank you.")], call_id="C-API-2")
    _start(client, call)
    assert _turn(client, call, 0).json()["status"] == "processed"
    assert _turn(client, call, 2).json()["status"] == "buffered"
    filled = _turn(client, call, 1).json()
    assert filled["status"] == "processed"
    verdict = client.post(f"/v1/calls/{call.call_id}/end").json()
    assert "turn_gap" not in " ".join(verdict["warnings"])


def test_duplicates_conflicts_and_unknown_calls(client):
    call = make_call([("agent", OPENING), ("customer", "Yes.")], call_id="C-API-3")
    _start(client, call)
    _turn(client, call, 0)
    assert _turn(client, call, 0).json()["status"] == "duplicate"
    tampered = {**call.turns[0].model_dump(mode="json"), "text": "changed"}
    assert client.post(f"/v1/calls/{call.call_id}/turns", json=tampered).status_code == 409
    assert client.post("/v1/calls/NOPE/turns", json=call.turns[0].model_dump(mode="json")).status_code == 404
    v1 = client.post(f"/v1/calls/{call.call_id}/end").json()
    assert client.post(f"/v1/calls/{call.call_id}/end").json() == v1
    assert _turn(client, call, 1).status_code == 409  # finished
    assert client.get(f"/v1/calls/{call.call_id}/verdict").json() == v1
    assert _start(client, call).status_code == 409


def test_post_call_audit_is_idempotent(client):
    call = make_call([("agent", OPENING), ("customer", "Yes, speaking."),
                      ("agent", "Please share the OTP you just received.")], call_id="C-API-4")
    body = call.model_dump(mode="json")
    first = client.post("/v1/audit", json=body).json()
    second = client.post("/v1/audit", json=body).json()
    assert first == second and first["status"] == "VIOLATION"
    assert client.sink.count_alerts() == len(first["violations"])


def test_invalid_payloads_are_rejected_with_422(client):
    assert client.post("/v1/calls/start", json={"call_id": "x"}).status_code == 422
    assert client.post("/v1/audit", json={"call_id": "C", "turns": "nope"}).status_code == 422

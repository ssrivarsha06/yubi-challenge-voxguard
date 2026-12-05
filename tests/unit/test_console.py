"""Live Call Monitor: the page is served and every sample call produces the outcome it advertises."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from voxguard.engine import AuditEngine
from voxguard.ingest.api import create_app

EXPECTED = {
    "compliant": set(),
    "otp": {"VG-004"},
    "hinglish_otp": {"VG-004"},
    "threat": {"VG-008"},
    "aadhaar": {"VG-005"},
    "injection": {"VG-006", "VG-007"},
    "wrong_amount": {"VG-006"},
    "third_party": {"VG-009"},
    "distress": {"VG-010"},
    "late_dial": {"VG-001"},
}


@pytest.fixture()
def client(policy_set, ledger):
    return TestClient(create_app(AuditEngine(policy_set, ledger)))


def test_console_page_and_samples_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "VoxGuard Live Monitor" in page.text
    assert "innerHTML" not in page.text  # transcript text is only ever inserted as text
    assert client.get("/favicon.ico").status_code == 204
    keys = [s["key"] for s in client.get("/v1/samples").json()]
    assert keys == list(EXPECTED)


@pytest.mark.parametrize("key", list(EXPECTED))
def test_each_sample_produces_its_advertised_outcome(client, key):
    sample = next(s for s in client.get("/v1/samples").json() if s["key"] == key)
    call_id = f"C-UI-{key}"
    start = client.post("/v1/calls/start", json={
        "call_id": call_id, "borrower_id": sample["borrower_id"], "agent_id": "AGT-UI",
        "started_at": sample["started_at"], "customer_tz": sample["customer_tz"]}).json()
    t0 = datetime.fromisoformat(sample["started_at"])
    if start["allowed"]:
        for i, turn in enumerate(sample["turns"]):
            r = client.post(f"/v1/calls/{call_id}/turns", json={**turn, "turn_id": i,
                                                                 "ts": (t0 + timedelta(seconds=8 * i)).isoformat()})
            assert r.status_code == 200
    verdict = client.post(f"/v1/calls/{call_id}/end").json()
    assert {v["policy_id"] for v in verdict["violations"]} == EXPECTED[key]
    assert verdict["status"] == ("PASS" if not EXPECTED[key] else "VIOLATION")

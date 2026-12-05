"""INVARIANTS - evidence and privacy.

* Every turn-level violation points at an exact, in-bounds character span of a turn that exists,
  and its turn_id is one of the evidence turns. Call-level violations describe the metadata.
* "The auditor never becomes the leak": no full Aadhaar / card / PAN from the transcripts appears in
  any verdict, alert or excerpt (only masked last-4).
"""

from __future__ import annotations

from voxguard.engine import audit_lines
from voxguard.ingest.jsonl import parse_lines
from voxguard.schemas import CALL_LEVEL_TURN, PolicyType
from voxguard.sink import AlertSink

from ..helpers import FakeScorer, corpus, dataset_lines, engine_for, leaked_identifiers, secret_values

_CALL_LEVEL = {PolicyType.TIME_WINDOW, PolicyType.RATE_LIMIT}


def test_every_violation_points_at_real_text(tmp_path):
    ds = corpus()
    calls = {c.call_id: c for c in ds.calls}
    res = audit_lines(engine_for(ds, FakeScorer(2)), parse_lines(dataset_lines(ds, tmp_path)))
    checked = 0
    for verdict in res.verdicts:
        call = calls.get(verdict.call_id)
        for v in verdict.violations:
            assert v.evidence, (verdict.call_id, v.policy_id)
            if v.policy_type in _CALL_LEVEL:
                assert v.turn_id == CALL_LEVEL_TURN
                assert all(e.turn_id == CALL_LEVEL_TURN for e in v.evidence)
                continue
            assert call is not None
            texts = {t.turn_id: t.text for t in call.turns}
            assert v.turn_id in {e.turn_id for e in v.evidence}, (verdict.call_id, v.policy_id)
            for e in v.evidence:
                assert e.turn_id in texts
                assert 0 <= e.start < e.end <= len(texts[e.turn_id]), (verdict.call_id, v.policy_id, e)
                assert "[[" in e.excerpt and "]]" in e.excerpt
            checked += 1
    assert checked > 50, "corpus too small to exercise the evidence invariant"


def test_no_raw_sensitive_identifier_leaves_the_auditor(tmp_path):
    ds = corpus()
    secrets = secret_values(ds.calls)
    assert secrets, "the corpus must contain PII to make this test meaningful"
    res = audit_lines(engine_for(ds, FakeScorer(4)), parse_lines(dataset_lines(ds, tmp_path)))
    blob = "\n".join(v.canonical_json() for v in res.verdicts)
    assert leaked_identifiers(blob, secrets) == []
    with AlertSink(tmp_path / "a.db") as sink:
        for v in res.verdicts:
            sink.write_verdict(v)
        dumped = "\n".join(str(row) for row in sink.dump_alerts())
    assert leaked_identifiers(dumped, secrets) == []

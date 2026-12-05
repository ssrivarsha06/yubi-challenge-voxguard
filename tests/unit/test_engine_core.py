"""Unit tests for the lead-owned core: canonicalisation, ingestion, evidence, policy loading,
session cascade semantics and pipeline planning."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
import yaml

from voxguard.analysis import CallContext, ReviewFinding, WarningFinding
from voxguard.detectors.base import Span
from voxguard.engine import AuditEngine, audit_lines
from voxguard.engine.canonicalize import canonical_turns
from voxguard.engine.pipeline import partition_of
from voxguard.errors import InvalidCallError, PolicyConfigError
from voxguard.evidence import build_evidence, call_level_evidence, redact_text
from voxguard.ingest.jsonl import parse_line, parse_lines
from voxguard.ml.base import JudgeDecision
from voxguard.policy import load_policy_set, parse_policy_set
from voxguard.schemas import Action, Severity, Source, VerdictStatus, Violation

from ..conftest import CALL_START, DEFAULT_POLICIES, make_analysis, make_call, make_turn


# ---- canonical_turns ------------------------------------------------------------------------
def test_turns_are_ordered_by_turn_id_and_identical_duplicates_dropped():
    t0, t1, t2 = make_turn(0, "agent", "a"), make_turn(1, "customer", "b"), make_turn(2, "agent", "c")
    turns, warnings = canonical_turns(make_call([t2, t0, t1, t1]))
    assert [t.turn_id for t in turns] == [0, 1, 2]
    assert "turns_reordered" in warnings and "duplicate_turns_dropped:1" in warnings


def test_conflicting_duplicate_turn_id_is_rejected():
    with pytest.raises(InvalidCallError):
        canonical_turns(make_call([make_turn(0, "agent", "a"), make_turn(0, "agent", "different")]))


def test_gaps_skew_unknown_fields_and_empty_calls_are_warnings():
    late = make_turn(0, "agent", "a", ts=CALL_START + timedelta(seconds=30))
    early = make_turn(3, "customer", "b", ts=CALL_START - timedelta(hours=1))
    call = make_call([late, early], recording_url="s3://x")
    _turns, warnings = canonical_turns(call)
    assert "turn_gap:0-3" in warnings
    assert "non_monotonic_timestamps" in warnings
    assert "turn_before_call_start" in warnings
    assert "unknown_field:call.recording_url" in warnings
    assert canonical_turns(make_call([]))[1] == ["empty_call"]


# ---- JSONL ingestion ------------------------------------------------------------------------
def test_parse_line_assigns_synthetic_ids_and_keeps_errors():
    assert parse_line("{not json", 7).call_id == "line-000007"
    assert parse_line("[1, 2]", 8).error == "record is not a JSON object"
    bad_id = parse_line(json.dumps({"call_id": "has space"}), 9)
    assert bad_id.call_id == "line-000009" and bad_id.record is None
    kept = parse_line(json.dumps({"call_id": "C-1", "borrower_id": "B-1"}), 10)
    assert kept.call_id == "C-1" and kept.record is None and "schema validation failed" in kept.error
    assert parse_line(b"\xff\xfe", 11).error.startswith("invalid UTF-8")


def test_naive_timestamps_and_unknown_zones_are_unparseable():
    good = make_call([("agent", "hi")]).model_dump(mode="json")
    naive = {**good, "started_at": "2026-12-03T10:30:00"}
    zone = {**good, "customer_tz": "Mars/Olympus"}
    assert parse_line(json.dumps(good), 1).record is not None
    assert parse_line(json.dumps(naive), 2).record is None
    assert parse_line(json.dumps(zone), 3).record is None


def test_blank_lines_are_not_records():
    good = make_call([("agent", "hi")]).model_dump_json()
    parsed = list(parse_lines(["", "   ", good, "\n"]))
    assert len(parsed) == 1 and parsed[0].line_no == 3


# ---- evidence & redaction -------------------------------------------------------------------
def test_redaction_keeps_only_last_four_alphanumerics():
    text = "aadhaar 2341 2341 2346 ok"
    assert redact_text(text, [(8, 22)]) == "aadhaar **** **** 2346 ok"
    assert redact_text("abc", []) == "abc"


def test_build_evidence_marks_span_and_redacts_pii(policy_set):
    from voxguard.detectors.base import Match

    turn = make_turn(0, "agent", "Your aadhaar is 2341 2341 2346, please confirm.")
    pii = Match(kind="pii.aadhaar", spans=(Span(0, 16, 30),), value="234123412346")
    ta = make_analysis(turn, pii=[pii])
    (ev,) = build_evidence([Span(0, 16, 30)], {0: ta}, context_chars=10)
    assert "[[**** **** 2346]]" in ev.excerpt
    assert "2341" not in ev.excerpt
    with pytest.raises(ValueError):
        build_evidence([Span(0, 5, 999)], {0: ta})
    assert call_level_evidence("x")[0].turn_id == -1


# ---- policy loading -------------------------------------------------------------------------
def _pack() -> dict:
    return yaml.safe_load(DEFAULT_POLICIES.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda d: d["policies"][3]["params"].update(predicate="nope"), "unknown predicate"),
        (lambda d: d["predicates"]["credential_request"]["any_of"].append({"regex": "(unclosed"}), "invalid regex"),
        (lambda d: d["policies"].append(dict(d["policies"][0])), "duplicate policy id"),
        (lambda d: d["policies"][0].update(type="rate_limit"), "max_calls"),
        (lambda d: d["settings"]["ml"].update(review_band=[0.7, 0.3]), "review_band"),
        (lambda d: d["policies"][0]["params"].update(start="20:00"), "start < end"),
        (lambda d: d["predicates"]["account_detail"]["any_of"].append({"detector": "ml.unknown"}), "unknown detector"),
        (lambda d: d["policies"][0].update(colour="red"), "colour"),
    ],
)
def test_invalid_policy_packs_fail_at_load_time(mutate, needle):
    data = _pack()
    mutate(data)
    with pytest.raises(PolicyConfigError) as exc:
        parse_policy_set(data)
    assert needle in str(exc.value)


def test_policy_fingerprint_is_stable_and_content_sensitive(tmp_path):
    a = load_policy_set(DEFAULT_POLICIES)
    assert a.fingerprint() == load_policy_set(DEFAULT_POLICIES).fingerprint()
    data = _pack()
    data["policies"][1]["params"]["max_calls"] = 4
    assert parse_policy_set(data).fingerprint() != a.fingerprint()
    with pytest.raises(PolicyConfigError):
        load_policy_set(tmp_path / "missing.yaml")


# ---- session cascade semantics (scripted monitor) ---------------------------------------------
class _ScriptedMonitor:
    def __init__(self, script):
        self.script = script

    def on_start(self):
        return list(self.script.get("start", []))

    def on_turn(self, ta):
        return list(self.script.get(ta.turn_id, []))

    def on_end(self):
        return list(self.script.get("end", []))


def _violation(policy_set, pid: str, turn_id: int, source: Source, conf: float = 1.0) -> Violation:
    p = policy_set.policy(pid)
    return Violation(policy_id=pid, policy_name=p.name, policy_type=p.type, severity=p.severity, action=p.action,
                     source=source, detector="test", confidence=conf, turn_id=turn_id, evidence=(), message="m")


def _engine(policy_set, ledger, script, judge=None) -> AuditEngine:
    engine = AuditEngine(policy_set, ledger, judge=judge)
    engine.suite.start_call = lambda ctx: _ScriptedMonitor(script)  # type: ignore[method-assign]
    return engine


def test_deterministic_violation_is_never_replaced_by_ml(policy_set, ledger):
    script = {1: [_violation(policy_set, "VG-008", 1, Source.DETERMINISTIC),
                  _violation(policy_set, "VG-008", 1, Source.ML, 0.9)],
              2: [_violation(policy_set, "VG-008", 2, Source.ML, 0.8),
                  _violation(policy_set, "VG-008", 2, Source.DETERMINISTIC)]}
    v = _engine(policy_set, ledger, script).audit(make_call([("agent", "a"), ("agent", "b"), ("agent", "c")]))
    assert [(x.turn_id, x.source) for x in v.violations] == [(1, Source.DETERMINISTIC), (2, Source.DETERMINISTIC)]
    assert v.status is VerdictStatus.VIOLATION and v.max_severity is Severity.CRITICAL
    assert Action.TERMINATE_CALL in v.actions


def test_review_is_suppressed_by_a_violation_for_the_same_key(policy_set, ledger):
    review = ReviewFinding("VG-008", 1, "ml.abuse", 0.5, (Span(1, 0, 1),))
    script = {1: [review], 2: [_violation(policy_set, "VG-003", 2, Source.DETERMINISTIC)],
              "end": [_violation(policy_set, "VG-008", 1, Source.DETERMINISTIC), WarningFinding("w:1")]}
    v = _engine(policy_set, ledger, script).audit(make_call([("agent", "a"), ("agent", "b"), ("agent", "c")]))
    assert v.review_items == ()
    assert "w:1" in v.warnings


class _Judge:
    name = "scripted"

    def __init__(self, verdict: str | None):
        self.verdict = verdict

    def decide(self, request):
        if self.verdict is None:
            raise RuntimeError("network down")
        assert "2341" not in request.turn_text  # redacted before leaving the process
        return JudgeDecision(verdict=self.verdict, confidence=0.8, rationale="r", judge=self.name)


@pytest.mark.parametrize(
    ("verdict", "status", "reason"),
    [
        ("violation", VerdictStatus.VIOLATION, None),
        ("compliant", VerdictStatus.PASS, None),
        ("abstain", VerdictStatus.REVIEW, "judge_abstained"),
        (None, VerdictStatus.REVIEW, "judge_error"),
    ],
)
def test_uncertain_band_routing_through_the_judge(policy_set, ledger, verdict, status, reason):
    review = ReviewFinding("VG-008", 0, "ml.abuse", 0.5, (Span(0, 0, 4),))
    engine = _engine(policy_set, ledger, {0: [review]}, judge=_Judge(verdict))
    v = engine.audit(make_call([("agent", "abcd")]))
    assert v.status is status
    if verdict == "violation":
        assert v.violations[0].source is Source.LLM
    if verdict == "compliant":
        assert "judge_cleared:VG-008:0" in v.warnings
    if reason:
        assert v.review_items[0].reason == reason
        assert Action.FLAG_FOR_REVIEW in v.actions


def test_without_a_judge_uncertain_findings_become_review_items(policy_set, ledger):
    review = ReviewFinding("VG-008", 0, "ml.abuse", 0.5, (Span(0, 0, 4),))
    v = _engine(policy_set, ledger, {0: [review]}).audit(make_call([("agent", "abcd")]))
    assert v.status is VerdictStatus.REVIEW and v.review_items[0].reason == "uncertain_band"


def test_session_rejects_out_of_order_and_post_finish_turns(policy_set, ledger):
    engine = AuditEngine(policy_set, ledger)
    call = make_call([("agent", "a"), ("customer", "b")])
    session = engine.open(call)
    session.process_turn(call.turns[1])
    with pytest.raises(ValueError):
        session.process_turn(call.turns[0])
    verdict = session.finish()
    assert session.finish() is verdict
    with pytest.raises(RuntimeError):
        session.process_turn(make_turn(5, "agent", "x"))


def test_missing_ml_model_is_reported_not_silent(policy_set, ledger):
    v = AuditEngine(policy_set, ledger).audit(make_call([("agent", "hello")]))
    assert {"ml_unavailable:abuse", "ml_unavailable:distress"} <= set(v.warnings)


# ---- pipeline planning ------------------------------------------------------------------------
def test_pipeline_collapses_identical_records_and_isolates_conflicts(policy_set, ledger):
    call = make_call([("agent", "hello")], call_id="C-DUP")
    other = make_call([("agent", "different")], call_id="C-DUP")
    lines = [call.model_dump_json(), call.model_dump_json(), other.model_dump_json(), "{bad"]
    res = audit_lines(AuditEngine(policy_set, ledger), parse_lines(lines))
    ids = sorted(v.call_id for v in res.verdicts)
    assert ids == ["C-DUP", "C-DUP#line000003", "line-000004"]
    assert res.n_duplicates == 1 and res.n_records == 4


def test_partitioning_is_stable_across_processes():
    assert partition_of("B-0001", 8) == partition_of("B-0001", 8)
    assert {partition_of(f"B-{i:04d}", 4) for i in range(200)} == {0, 1, 2, 3}


def test_call_context_evidence_helpers(ledger):
    ctx = CallContext(meta=make_call([]), borrower=ledger.get("B-0001"))
    assert ctx.call_evidence("started 19:00")[0].excerpt == "started 19:00"


def test_calls_are_audited_in_started_at_order_for_the_frequency_cap(policy_set, ledger):
    base = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    calls = [make_call([("agent", "hi")], call_id=f"C-{i}", started_at=base + timedelta(minutes=10 * i))
             for i in range(5)]
    forward = audit_lines(AuditEngine(policy_set, ledger), parse_lines([c.model_dump_json() for c in calls]))
    backward = audit_lines(AuditEngine(policy_set, ledger), parse_lines([c.model_dump_json() for c in calls[::-1]]))
    assert [v.canonical_json() for v in forward.verdicts] == [v.canonical_json() for v in backward.verdicts]

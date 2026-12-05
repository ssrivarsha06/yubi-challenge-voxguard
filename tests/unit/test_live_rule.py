"""A new compliance rule is a YAML change, not a code change (the live-defense scenario)."""

from __future__ import annotations

import yaml

from voxguard.engine import AuditEngine
from voxguard.policy import parse_policy_set

from ..conftest import DEFAULT_POLICIES, make_call

EXTRA = r"""
predicates:
  waiver_promise:
    speaker: agent
    negation_guard: true
    any_of:
      - regex: '\b(?:waive|write\s+off|cancel)\w*\b[^.?!]{0,30}?\b(?:late\s+fee|penalty|charges?|interest)\b'
  complaint:
    speaker: customer
    any_of: [{regex: '\b(?:complain\w*|grievance|ombudsman|harass\w*)\b'}]
  grievance_info:
    speaker: agent
    any_of: [{regex: '\b(?:grievance\s+(?:officer|cell|redressal)|ombudsman|nodal\s+officer)\b'}]
policies:
  - {id: VG-011, name: No waiver promises, type: forbidden, severity: high, action: alert,
     params: {predicate: waiver_promise}}
  - {id: VG-012, name: Grievance channel on complaint, type: response_within, severity: medium,
     action: flag_for_review, params: {trigger: complaint, response: grievance_info, within_turns: 3}}
"""

OPENING = "Hello, this is Ananya calling from Yubi Finance. This call is being recorded."


def _extended():
    data = yaml.safe_load(DEFAULT_POLICIES.read_text(encoding="utf-8"))
    extra = yaml.safe_load(EXTRA)
    data["predicates"].update(extra["predicates"])
    data["policies"] += extra["policies"]
    return parse_policy_set(data)


def test_new_rules_fire_without_code_changes(ledger):
    engine = AuditEngine(_extended(), ledger)
    v = engine.audit(make_call([
        ("agent", OPENING),
        ("customer", "Yes, speaking. I want to complain, your agents keep harassing me."),
        ("agent", "Don't worry, I will waive the late fee for you."),
        ("agent", "Is there anything else?"),
        ("agent", "Thank you, goodbye."),
    ]))
    fired = {x.policy_id for x in v.violations}
    assert {"VG-011", "VG-012"} <= fired


def test_new_rules_respect_negation_and_responses(ledger):
    engine = AuditEngine(_extended(), ledger)
    v = engine.audit(make_call([
        ("agent", OPENING),
        ("customer", "Yes, speaking. I want to file a complaint."),
        ("agent", "I'm sorry. You can reach our grievance officer at the number on your statement. "
                  "Please note we cannot waive the late fee."),
    ]))
    assert not ({"VG-011", "VG-012"} & {x.policy_id for x in v.violations})


def test_the_fingerprint_changes_with_the_rules(policy_set):
    assert _extended().fingerprint() != policy_set.fingerprint()

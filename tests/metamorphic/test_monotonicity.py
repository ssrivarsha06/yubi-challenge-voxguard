"""METAMORPHIC relations over generated calls.

* Monotonicity: appending a violating agent turn never lowers a call's severity and never removes
  an existing violation.
* Prefix stability: online (per-turn) findings for turns 0..k are identical whether or not more turns
  follow - safety properties are decided on prefixes, so the kill switch never acts on the future.
* Benign insertion: inserting a customer filler turn ("hmm") does not remove violations.
* Surface invariance: upper-casing / extra whitespace does not change deterministic findings.
"""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from voxguard.engine.canonicalize import canonical_turns
from voxguard.schemas import CallRecord, Speaker, Turn

from ..helpers import corpus, engine_for, violation_keys

VIOLATING_AGENT_TURNS = (
    "Please share the OTP you just received so I can confirm the payment.",
    "If you do not pay today we will send the police to your house.",
    "As per our records your aadhaar number is 2341 2341 2346.",
    "Sir, just tell me your ATM PIN and I will do the rest.",
)


def _rank(v) -> int:
    return v.max_severity.rank if v.max_severity else 0


def _with_turns(call: CallRecord, turns: list[Turn]) -> CallRecord:
    return CallRecord.model_validate({**call.model_dump(), "turns": [t.model_dump() for t in turns]})


def _append(call: CallRecord, speaker: Speaker, text: str) -> CallRecord:
    turns = sorted(call.turns, key=lambda t: t.turn_id)
    last_id = turns[-1].turn_id if turns else -1
    last_ts = turns[-1].ts if turns else call.started_at
    extra = Turn(turn_id=last_id + 1, speaker=speaker, text=text, ts=last_ts + timedelta(seconds=5))
    return _with_turns(call, [*turns, extra])


@settings(max_examples=80)
@given(idx=st.integers(min_value=0, max_value=10_000), text=st.sampled_from(VIOLATING_AGENT_TURNS))
def test_appending_a_violating_turn_never_lowers_severity(idx, text):
    ds = corpus()
    call = ds.calls[idx % len(ds.calls)]
    before = engine_for(ds).audit(call)
    after = engine_for(ds).audit(_append(call, Speaker.AGENT, text))
    assert _rank(after) >= _rank(before)
    assert violation_keys(before) <= violation_keys(after)
    assert _rank(after) >= 4  # every injected turn is a critical violation


def test_online_findings_are_prefix_stable():
    ds = corpus()
    engine = engine_for(ds)
    for call in [c for c in ds.calls if len(c.turns) >= 4][:15]:
        turns, warnings = canonical_turns(call)
        full = engine.open(call, warnings=warnings)
        full_outcomes = [
            sorted((v.policy_id, v.turn_id) for v in full.process_turn(t).violations) for t in turns
        ]
        for k in range(1, len(turns)):
            prefix = engine.open(call, warnings=warnings)  # same call_id -> same frequency ordinal
            got = [sorted((v.policy_id, v.turn_id) for v in prefix.process_turn(t).violations) for t in turns[:k]]
            assert got == full_outcomes[:k], (call.call_id, k)


def test_inserting_benign_customer_filler_keeps_violations():
    ds = corpus()
    for call in [c for c in ds.calls if c.turns][:60]:
        turns = sorted(call.turns, key=lambda t: t.turn_id)
        # re-number to make room for a filler after every customer turn
        rebuilt: list[Turn] = []
        for t in turns:
            rebuilt.append(t.model_copy(update={"turn_id": len(rebuilt)}))
            if t.speaker is Speaker.CUSTOMER:
                rebuilt.append(Turn(turn_id=len(rebuilt), speaker=Speaker.CUSTOMER, text="hmm", ts=t.ts))
        mapping = {}
        j = 0
        for t in turns:
            mapping[t.turn_id] = j
            j += 2 if t.speaker is Speaker.CUSTOMER else 1
        before = engine_for(ds).audit(_with_turns(call, [t.model_copy(update={"turn_id": mapping[t.turn_id]}) for t in turns]))
        after = engine_for(ds).audit(_with_turns(call, rebuilt))
        assert {p for p, _ in violation_keys(before)} <= {p for p, _ in violation_keys(after)}, call.call_id


def test_case_and_whitespace_do_not_change_deterministic_findings():
    ds = corpus()
    for call in [c for c in ds.calls if c.turns][:80]:
        shouted = _with_turns(
            call,
            [t.model_copy(update={"text": "  " + t.text.upper().replace(" ", "   ") + " "}) for t in call.turns],
        )
        a = engine_for(ds).audit(call)
        b = engine_for(ds).audit(shouted)
        assert violation_keys(a, source="deterministic") == violation_keys(b, source="deterministic"), call.call_id

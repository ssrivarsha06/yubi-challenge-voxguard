"""INVARIANT - hard-rule supremacy: no ML score and no LLM judgement can remove or downgrade a
deterministic violation. ML/LLM can only ADD findings on top of the deterministic floor."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from voxguard.schemas import Source

from ..helpers import ConstantJudge, FakeScorer, corpus, engine_for, violation_keys


def _rank(verdict) -> int:
    return verdict.max_severity.rank if verdict.max_severity else 0


def _check(ds, scorer, judge=None, n: int = 120) -> None:
    calls = sorted(ds.calls, key=lambda c: (c.started_at, c.call_id))[:n]
    base, noisy = engine_for(ds), engine_for(ds, scorer=scorer, judge=judge)
    for call in calls:
        b, m = base.audit(call), noisy.audit(call)
        det = violation_keys(b, source=Source.DETERMINISTIC.value)
        assert det <= violation_keys(m, source=Source.DETERMINISTIC.value), call.call_id
        assert _rank(m) >= _rank(b), call.call_id


@settings(max_examples=20)
@given(seed=st.integers(min_value=0, max_value=1_000_000))
def test_random_ml_scores_never_remove_deterministic_violations(seed):
    _check(corpus(), FakeScorer(seed))


def test_extreme_ml_scores():
    ds = corpus()
    _check(ds, FakeScorer(override=lambda _l, _t: 0.0))
    _check(ds, FakeScorer(override=lambda _l, _t: 1.0))
    _check(ds, FakeScorer(override=lambda _l, _t: 0.5))  # everything in the uncertain band


def test_llm_judge_clearing_everything_cannot_clear_hard_rules():
    ds = corpus()
    judge = ConstantJudge("compliant")
    _check(ds, FakeScorer(override=lambda _l, _t: 0.5), judge=judge)
    assert judge.requests, "the uncertain band must have reached the judge"


def test_judge_only_ever_sees_redacted_text():
    from ..helpers import secret_values

    ds = corpus()
    judge = ConstantJudge("violation")
    engine = engine_for(ds, scorer=FakeScorer(override=lambda _l, _t: 0.5), judge=judge)
    for call in ds.calls:
        engine.audit(call)
    secrets = secret_values(ds.calls)
    assert judge.requests
    for req in judge.requests:
        blob = req.turn_text + " ".join(t for _s, t in req.context)
        digits = "".join(ch for ch in blob if ch.isdigit())
        assert not [s for s in secrets if s.isdigit() and s in digits], req.policy_id

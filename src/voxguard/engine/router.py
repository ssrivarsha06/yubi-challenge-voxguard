"""Cascade router for the uncertain ML band.

Order of authority (never inverted):
  1. deterministic monitors (regex / checksum / ledger / clock)  - always win, never downgraded
  2. calibrated ML with p >= hi                                   - a violation with confidence p
  3. lo <= p < hi -> LLM judge (optional): confirm -> violation (source=llm), clear -> dismissed,
     abstain/unavailable -> human REVIEW item (fail closed: uncertainty is never silently passed)
The judge only ever sees PII-redacted text.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from voxguard.analysis import CallContext, ReviewFinding
from voxguard.evidence import redact_text
from voxguard.ml.base import Judge, JudgeRequest
from voxguard.policy.model import PolicySpec
from voxguard.schemas import ReviewItem, Source, Violation

logger = logging.getLogger(__name__)
JUDGE_CONTEXT_TURNS = 4


@dataclass(frozen=True, slots=True)
class Dismissed:
    """The judge cleared an uncertain finding (kept as an audit warning, not a review item)."""

    policy_id: str
    turn_id: int
    rationale: str


def _redacted(ctx: CallContext, turn_id: int) -> str:
    ta = ctx.turns[turn_id]
    return redact_text(ta.text, ta.redaction_spans())


def build_judge_request(finding: ReviewFinding, policy: PolicySpec, ctx: CallContext) -> JudgeRequest:
    ta = ctx.turns[finding.turn_id]
    previous = sorted(tid for tid in ctx.turns if tid < finding.turn_id)[-JUDGE_CONTEXT_TURNS:]
    return JudgeRequest(
        policy_id=policy.id,
        policy_name=policy.name,
        policy_description=policy.description,
        detector=finding.detector,
        probability=round(finding.probability, 6),
        turn_id=finding.turn_id,
        speaker=ta.speaker,
        turn_text=_redacted(ctx, finding.turn_id),
        context=tuple((ctx.turns[t].speaker.value, _redacted(ctx, t)) for t in previous),
    )


def resolve_review(
    finding: ReviewFinding,
    policy: PolicySpec,
    ctx: CallContext,
    judge: Judge | None,
) -> Violation | ReviewItem | Dismissed:
    evidence = ctx.evidence(finding.spans)
    if judge is None:
        return ReviewItem(
            policy_id=policy.id,
            turn_id=finding.turn_id,
            detector=finding.detector,
            probability=finding.probability,
            reason="uncertain_band",
            evidence=evidence,
        )
    try:
        decision = judge.decide(build_judge_request(finding, policy, ctx))
    except Exception as exc:  # a judge must never take the auditor down
        logger.warning("judge %s failed: %s", getattr(judge, "name", "?"), exc)
        decision = None
    if decision is not None and decision.verdict == "violation":
        return Violation(
            policy_id=policy.id,
            policy_name=policy.name,
            policy_type=policy.type,
            severity=policy.severity,
            action=policy.action,
            source=Source.LLM,
            detector=f"{finding.detector}+llm:{decision.judge}",
            confidence=decision.confidence,
            turn_id=finding.turn_id,
            evidence=evidence,
            message=f"LLM judge confirmed uncertain {finding.detector} (p={finding.probability:.2f}): "
            f"{decision.rationale[:200]}",
        )
    if decision is not None and decision.verdict == "compliant":
        return Dismissed(policy.id, finding.turn_id, decision.rationale[:200])
    reason = "judge_abstained" if decision is not None else "judge_error"
    return ReviewItem(
        policy_id=policy.id,
        turn_id=finding.turn_id,
        detector=finding.detector,
        probability=finding.probability,
        reason=reason,
        evidence=evidence,
    )

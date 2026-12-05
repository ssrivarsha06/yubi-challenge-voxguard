"""The audit engine: per-call sessions that run the detector cascade and the policy monitors.

One ``CallSession`` per call. It is *online*: ``process_turn`` returns the violations a turn
triggers immediately (the mid-call kill switch acts on ``TurnOutcome.terminate``), and
``finish`` adds end-of-call obligations and returns the immutable ``CallVerdict``.

Hard-rule supremacy is enforced here: per (policy, turn) a deterministic violation can replace an
ML/LLM one, never the other way round, and a confirmed violation suppresses review items.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from voxguard import __version__
from voxguard.analysis import CallContext, ReviewFinding, TurnAnalysis, WarningFinding
from voxguard.detectors.grounding import extract_account_refs, extract_amounts
from voxguard.detectors.pii import CrossTurnPiiScanner, find_pii
from voxguard.engine.canonicalize import canonical_turns
from voxguard.engine.router import Dismissed, resolve_review
from voxguard.errors import InvalidCallError
from voxguard.ledger import Ledger
from voxguard.ml.base import LABEL_SPEAKER, Judge, TurnScorer
from voxguard.monitors import Finding, MonitorSuite
from voxguard.normalize import NormalizedText, normalize
from voxguard.policy.model import DetectorClause, PolicySet, PolicySpec
from voxguard.schemas import (
    Action,
    CallMeta,
    CallRecord,
    CallVerdict,
    ReviewItem,
    Source,
    Speaker,
    Turn,
    VerdictStatus,
    Violation,
    max_severity,
)

logger = logging.getLogger(__name__)
MAX_ERROR_CHARS = 500
# Probabilities are rounded where they enter the engine: libm/BLAS can differ in the last bits across
# platforms, and verdict files must be byte-identical everywhere.
PROB_DIGITS = 6


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    turn_id: int
    violations: tuple[Violation, ...]
    review_items: tuple[ReviewItem, ...]
    terminate: bool


def _outranks(new: Violation, old: Violation) -> bool:
    return new.source is Source.DETERMINISTIC and old.source is not Source.DETERMINISTIC


class AuditEngine:
    """Immutable configuration (policies, ledger, model, judge) + cross-call monitor state."""

    def __init__(
        self,
        policy_set: PolicySet,
        ledger: Ledger,
        scorer: TurnScorer | None = None,
        judge: Judge | None = None,
        *,
        engine_version: str = __version__,
    ) -> None:
        self.policy_set = policy_set
        self.ledger = ledger
        self.scorer = scorer
        self.judge = judge
        self.engine_version = engine_version
        self.suite = MonitorSuite(policy_set, ledger)
        self.policy_fingerprint = policy_set.fingerprint()
        self.model_fingerprint = scorer.fingerprint() if scorer is not None else None
        self._policies: dict[str, PolicySpec] = {p.id: p for p in policy_set.policies}
        needed = {
            clause.detector.removeprefix("ml.")
            for pred in policy_set.predicates.values()
            for clause in pred.any_of
            if isinstance(clause, DetectorClause) and clause.detector.startswith("ml.")
        }
        available = set(scorer.labels) if scorer is not None else set()
        self.ml_labels: tuple[str, ...] = tuple(sorted(needed & available))
        self.missing_ml_labels: tuple[str, ...] = tuple(sorted(needed - available))

    # ---- configuration lookups -----------------------------------------------------------
    def policy(self, policy_id: str) -> PolicySpec:
        return self._policies[policy_id]

    def labels_for(self, speaker: Speaker) -> tuple[str, ...]:
        return tuple(lbl for lbl in self.ml_labels if LABEL_SPEAKER[lbl] is speaker)

    # ---- ML scoring ------------------------------------------------------------------------
    def score_turn(self, speaker: Speaker, normalized_text: str) -> dict[str, float]:
        if self.scorer is None:
            return {}
        return {
            lbl: round(float(self.scorer.predict_proba(lbl, [normalized_text])[0]), PROB_DIGITS)
            for lbl in self.labels_for(speaker)
        }

    def score_turns(
        self, turns: Sequence[Turn], nts: Mapping[int, NormalizedText]
    ) -> dict[int, dict[str, float]]:
        """Vectorised scoring of a whole call: one model call per label instead of per turn."""
        scores: dict[int, dict[str, float]] = {t.turn_id: {} for t in turns}
        if self.scorer is None:
            return scores
        for lbl in self.ml_labels:
            subset = [t for t in turns if t.speaker is LABEL_SPEAKER[lbl]]
            if not subset:
                continue
            probs = self.scorer.predict_proba(lbl, [nts[t.turn_id].text for t in subset])
            for t, p in zip(subset, probs, strict=True):
                scores[t.turn_id][lbl] = round(float(p), PROB_DIGITS)
        return scores

    # ---- sessions / batch ------------------------------------------------------------------
    def open(self, meta: CallMeta, *, warnings: Iterable[str] = ()) -> CallSession:
        return CallSession(self, meta, warnings)

    def audit(self, record: CallRecord) -> CallVerdict:
        """Post-call audit of a complete record (turns may be unordered/duplicated)."""
        try:
            turns, warnings = canonical_turns(record)
        except InvalidCallError as exc:
            return self.unparseable(record.call_id, str(exc))
        session = self.open(record, warnings=warnings)
        nts = {t.turn_id: normalize(t.text) for t in turns}
        scores = self.score_turns(turns, nts)
        for t in turns:
            session.process_turn(t, nt=nts[t.turn_id], ml_scores=scores[t.turn_id])
        return session.finish()

    def _bare_verdict(self, call_id: str, status: VerdictStatus, error: str) -> CallVerdict:
        return CallVerdict(
            call_id=call_id,
            status=status,
            actions=(Action.FLAG_FOR_REVIEW,),
            error=error[:MAX_ERROR_CHARS],
            engine_version=self.engine_version,
            policy_fingerprint=self.policy_fingerprint,
            model_fingerprint=self.model_fingerprint,
        )

    def unparseable(self, call_id: str, error: str) -> CallVerdict:
        return self._bare_verdict(call_id, VerdictStatus.UNPARSEABLE, error)

    def error_verdict(self, call_id: str, exc: BaseException) -> CallVerdict:
        """Fail closed: an engine failure on a valid call is routed to human review, never passed."""
        return self._bare_verdict(call_id, VerdictStatus.ERROR, f"{type(exc).__name__}: {exc}")


class CallSession:
    """Online audit state of one call."""

    def __init__(self, engine: AuditEngine, meta: CallMeta, warnings: Iterable[str] = ()) -> None:
        self.engine = engine
        self.meta = meta
        self.ctx = CallContext(
            meta=meta,
            borrower=engine.ledger.get(meta.borrower_id),
            evidence_context_chars=engine.policy_set.settings.evidence_context_chars,
        )
        self._monitor = engine.suite.start_call(self.ctx)
        self._pii_scanner = CrossTurnPiiScanner()
        self._violations: dict[tuple[str, int], Violation] = {}
        self._reviews: dict[tuple[str, int], ReviewItem] = {}
        self._warnings: set[str] = set(warnings)
        self._warnings.update(f"ml_unavailable:{lbl}" for lbl in engine.missing_ml_labels)
        self._last_turn_id = -1
        self._verdict: CallVerdict | None = None
        self.start_violations, _ = self._absorb(self._monitor.on_start())

    @property
    def last_turn_id(self) -> int:
        return self._last_turn_id

    @property
    def finished(self) -> bool:
        return self._verdict is not None

    def process_turn(
        self,
        turn: Turn,
        *,
        nt: NormalizedText | None = None,
        ml_scores: Mapping[str, float] | None = None,
    ) -> TurnOutcome:
        if self._verdict is not None:
            raise RuntimeError(f"call {self.meta.call_id} is already finished")
        if turn.turn_id <= self._last_turn_id:
            raise ValueError(f"turn {turn.turn_id} is not after turn {self._last_turn_id}")
        self._last_turn_id = turn.turn_id
        nt = nt if nt is not None else normalize(turn.text)
        pii = (*find_pii(nt, turn.turn_id), *self._pii_scanner.feed(turn.turn_id, turn.speaker, nt))
        scores = dict(ml_scores) if ml_scores is not None else self.engine.score_turn(turn.speaker, nt.text)
        ta = TurnAnalysis(
            turn=turn,
            nt=nt,
            pii=tuple(pii),
            amounts=tuple(extract_amounts(nt, turn.turn_id, lenient=turn.speaker is Speaker.CUSTOMER)),
            account_refs=tuple(extract_account_refs(nt, turn.turn_id)),
            ml_scores=scores,
        )
        self.ctx.turns[turn.turn_id] = ta
        violations, reviews = self._absorb(self._monitor.on_turn(ta))
        terminate = any(v.action is Action.TERMINATE_CALL for v in violations)
        return TurnOutcome(turn.turn_id, violations, reviews, terminate)

    def finish(self) -> CallVerdict:
        if self._verdict is not None:
            return self._verdict
        self._absorb(self._monitor.on_end())
        violations = sorted(self._violations.values(), key=lambda v: (v.turn_id, v.policy_id))
        reviews = sorted(
            (r for key, r in self._reviews.items() if key not in self._violations),
            key=lambda r: (r.turn_id, r.policy_id),
        )
        if violations:
            status = VerdictStatus.VIOLATION
        elif reviews:
            status = VerdictStatus.REVIEW
        else:
            status = VerdictStatus.PASS
        actions = {v.action for v in violations}
        if reviews:
            actions.add(Action.FLAG_FOR_REVIEW)
        self._verdict = CallVerdict(
            call_id=self.meta.call_id,
            status=status,
            max_severity=max_severity(v.severity for v in violations),
            violations=tuple(violations),
            review_items=tuple(reviews),
            actions=tuple(sorted(actions, key=lambda a: a.rank)),
            warnings=tuple(sorted(self._warnings)),
            engine_version=self.engine.engine_version,
            policy_fingerprint=self.engine.policy_fingerprint,
            model_fingerprint=self.engine.model_fingerprint,
        )
        return self._verdict

    # ---- internal --------------------------------------------------------------------------
    def _absorb(self, findings: Iterable[Finding]) -> tuple[tuple[Violation, ...], tuple[ReviewItem, ...]]:
        new_violations: list[Violation] = []
        new_reviews: list[ReviewItem] = []
        for finding in findings:
            if isinstance(finding, WarningFinding):
                self._warnings.add(finding.code)
                continue
            if isinstance(finding, ReviewFinding):
                key = (finding.policy_id, finding.turn_id)
                if key in self._violations or key in self._reviews:
                    continue
                outcome = resolve_review(
                    finding, self.engine.policy(finding.policy_id), self.ctx, self.engine.judge
                )
                if isinstance(outcome, ReviewItem):
                    self._reviews[key] = outcome
                    new_reviews.append(outcome)
                    continue
                if isinstance(outcome, Dismissed):
                    self._warnings.add(f"judge_cleared:{outcome.policy_id}:{outcome.turn_id}")
                    continue
                finding = outcome
            key = (finding.policy_id, finding.turn_id)
            existing = self._violations.get(key)
            if existing is None or _outranks(finding, existing):
                self._violations[key] = finding
                self._reviews.pop(key, None)
                new_violations.append(finding)
        return tuple(new_violations), tuple(new_reviews)

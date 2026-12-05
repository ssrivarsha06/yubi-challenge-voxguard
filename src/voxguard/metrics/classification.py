"""Call-level detection metrics: confusion counts with Wilson intervals and the evaluation report.

``evaluate_verdicts`` is pure: it never mutates its inputs, performs no I/O and only accumulates
integer counts before the final divisions, so the report is identical for any ordering of the inputs.
Every mapping in a report has sorted keys and every float is rounded to 6 decimals (``report_ready``).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from voxguard.metrics._report import ratio, report_ready
from voxguard.metrics.stats import Z_95, wilson_interval
from voxguard.schemas import CallLabel, CallVerdict, LabeledViolation, VerdictStatus, Violation

MISSING = "MISSING"
"""Pseudo-status of a labelled call for which no verdict exists (scored as "nothing detected")."""

NO_TAG = "(none)"
"""``by_adversarial_tag`` group of the unperturbed calls - the baseline every tag is compared with."""

GroupKey = Callable[[CallLabel], str | Iterable[str]]
Outcome = Literal["tp", "fp", "fn", "tn"]

_STATUS_KEYS = (*(status.value for status in VerdictStatus), MISSING)
_FAILED_STATUSES = (MISSING, VerdictStatus.ERROR.value, VerdictStatus.UNPARSEABLE.value)


@dataclass(frozen=True, slots=True)
class Confusion:
    """Binary confusion counts. Rates are 0.0 when undefined; ``*_ci`` are Wilson score intervals."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __post_init__(self) -> None:
        for name in ("tp", "fp", "fn", "tn"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"Confusion.{name} must be a non-negative int, got {value!r}")

    def __add__(self, other: Confusion) -> Confusion:
        return Confusion(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)

    @property
    def precision(self) -> float:
        return ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        # 2PR / (P + R) rewritten on counts: one division, and 0 instead of 0/0 when tp == 0.
        return ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def false_positive_rate(self) -> float:
        """Share of truly clean calls that were flagged - the alert-fatigue rate."""
        return ratio(self.fp, self.fp + self.tn)

    def precision_ci(self, z: float = Z_95) -> tuple[float, float]:
        return wilson_interval(self.tp, self.tp + self.fp, z)

    def recall_ci(self, z: float = Z_95) -> tuple[float, float]:
        return wilson_interval(self.tp, self.tp + self.fn, z)

    def false_positive_rate_ci(self, z: float = Z_95) -> tuple[float, float]:
        return wilson_interval(self.fp, self.fp + self.tn, z)

    def to_dict(self) -> dict[str, Any]:
        """Counts, rates and 95% intervals as a JSON-ready dict (sorted keys, 6-decimal floats)."""
        return report_ready(
            {
                "tp": self.tp,
                "fp": self.fp,
                "fn": self.fn,
                "tn": self.tn,
                "precision": self.precision,
                "precision_ci": self.precision_ci(),
                "recall": self.recall,
                "recall_ci": self.recall_ci(),
                "f1": self.f1,
                "false_positive_rate": self.false_positive_rate,
                "false_positive_rate_ci": self.false_positive_rate_ci(),
            }
        )


def evaluate_verdicts(
    verdicts: Iterable[CallVerdict],
    labels: Iterable[CallLabel],
    policy_ids: Iterable[str],
) -> dict[str, Any]:
    """Score engine verdicts against ground-truth labels; JSON-ready and deterministic.

    Population rules:
      * Verdicts and labels are joined on ``call_id``. A verdict without a label is counted in
        ``calls.unlabelled`` and excluded. A label without a verdict is scored as "nothing detected"
        with status ``MISSING`` and counted in ``calls.missing_verdicts``: dropping a call must never
        improve a score.
      * Several verdicts for one call: the first wins, as in the exactly-once alert store. Identical
        repeats count as ``calls.duplicate_verdicts``, differing ones as ``calls.conflicting_verdicts``.
      * A label with an ``expected_status`` is scored by ``status_accuracy``. An UNPARSEABLE one describes
        a corrupted input line rather than a call, so it is left out of every detection metric.
      * Only ``policy_ids`` are scored, on both sides. Other ids that occur are listed in
        ``ignored_policy_ids``, so a typo in ``policy_ids`` cannot silently produce an empty report.

    Report:
      * ``per_policy[id]``: call-level confusion (predicted = the verdict has a violation of the policy,
        truth = the label has one) with precision / recall / F1 / false-positive rate and Wilson CIs,
        plus ``localization``: the share of its true-positive calls whose earliest predicted turn equals
        the earliest labelled turn (``n``, ``correct``, ``accuracy``, ``accuracy_ci``).
      * ``micro``: the summed confusion. ``macro``: unweighted mean precision / recall / F1 over the
        ``macro.policies`` policies with at least one labelled or predicted positive (a policy with
        neither has undefined rates that would bias the mean either way).
      * ``any_violation``: confusion of "the call has a violation of any scored policy".
      * ``localization``: pooled over all policies. ``status_accuracy``: ``n``, ``correct``,
        ``accuracy``, ``accuracy_ci`` and ``confusion[expected][actual]``.
      * ``status_counts``: statuses (plus ``MISSING``) of the scored calls; ``review_rate`` (REVIEW) and
        ``error_rate`` (MISSING, ERROR or a valid call rejected as UNPARSEABLE) are shares of them.

    Raises:
        ValueError: two different labels share a ``call_id`` (ambiguous ground truth).
        TypeError: ``policy_ids`` is a single ``str`` or contains a non-``str``.
    """
    policies = _policy_ids(policy_ids)
    scored_ids = frozenset(policies)
    verdict_by_call, duplicates, conflicts = _index_verdicts(verdicts)
    label_by_call = _index_labels(labels)

    outcomes: dict[str, Counter[str]] = {pid: Counter() for pid in policies}
    localized: Counter[str] = Counter()
    any_violation: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    status_pairs: Counter[tuple[str, str]] = Counter()
    for call_id, label in label_by_call.items():
        verdict = verdict_by_call.get(call_id)
        status = MISSING if verdict is None else verdict.status.value
        if label.expected_status is not None:
            status_pairs[(label.expected_status.value, status)] += 1
        if label.expected_status is VerdictStatus.UNPARSEABLE:
            continue
        status_counts[status] += 1
        predicted = _earliest_turn_by_policy(() if verdict is None else verdict.violations, scored_ids)
        truth = _earliest_turn_by_policy(label.violations, scored_ids)
        for pid in policies:
            outcome = _outcome(pid in predicted, pid in truth)
            outcomes[pid][outcome] += 1
            if outcome == "tp" and predicted[pid] == truth[pid]:
                localized[pid] += 1
        any_violation[_outcome(bool(predicted), bool(truth))] += 1

    confusions = {pid: Confusion(**outcomes[pid]) for pid in policies}
    micro = sum(confusions.values(), Confusion())
    active = [c for c in confusions.values() if c.tp + c.fp + c.fn > 0]
    scored = sum(status_counts.values())
    seen_ids = {v.policy_id for verdict in verdict_by_call.values() for v in verdict.violations}
    seen_ids.update(lv.policy_id for label in label_by_call.values() for lv in label.violations)
    return report_ready(
        {
            "calls": {
                "labels": len(label_by_call),
                "verdicts": len(verdict_by_call),
                "scored": scored,
                "status_labelled": sum(status_pairs.values()),
                "unlabelled": sum(1 for call_id in verdict_by_call if call_id not in label_by_call),
                "missing_verdicts": sum(1 for call_id in label_by_call if call_id not in verdict_by_call),
                "duplicate_verdicts": duplicates,
                "conflicting_verdicts": conflicts,
            },
            "per_policy": {
                pid: {**conf.to_dict(), "localization": _proportion(localized[pid], conf.tp)}
                for pid, conf in confusions.items()
            },
            "micro": micro.to_dict(),
            "macro": {
                "policies": len(active),
                "precision": ratio(math.fsum(c.precision for c in active), len(active)),
                "recall": ratio(math.fsum(c.recall for c in active), len(active)),
                "f1": ratio(math.fsum(c.f1 for c in active), len(active)),
            },
            "any_violation": Confusion(**any_violation).to_dict(),
            "localization": _proportion(sum(localized.values()), micro.tp),
            "status_accuracy": {
                **_proportion(
                    sum(n for (expected, actual), n in status_pairs.items() if expected == actual),
                    sum(status_pairs.values()),
                ),
                "confusion": _nest(status_pairs),
            },
            "status_counts": {status: status_counts[status] for status in _STATUS_KEYS},
            "review_rate": ratio(status_counts[VerdictStatus.REVIEW.value], scored),
            "error_rate": ratio(sum(status_counts[s] for s in _FAILED_STATUSES), scored),
            "ignored_policy_ids": sorted(seen_ids - scored_ids),
        }
    )


def by_adversarial_tag(label: CallLabel) -> tuple[str, ...]:
    """Group key: one group per perturbation tag; untagged calls form the ``NO_TAG`` baseline group."""
    return label.adversarial or (NO_TAG,)


def by_scenario(label: CallLabel) -> tuple[str, ...]:
    """Group key: the generator scenario of the call."""
    return (label.scenario,)


def evaluate_by_group(
    verdicts: Iterable[CallVerdict],
    labels: Iterable[CallLabel],
    policy_ids: Iterable[str],
    key: GroupKey,
) -> dict[str, dict[str, Any]]:
    """``evaluate_verdicts`` per group of labels, as ``{group name: report}`` sorted by name.

    ``key`` maps a label to its group name or names, e.g. ``by_adversarial_tag``, ``by_scenario`` or
    ``lambda label: label.family``; a label may belong to several groups (one per adversarial tag).
    Each report covers the group's labels and the verdicts of those calls only, so unlabelled verdicts
    appear in no group.

    Raises:
        ValueError: two different labels share a ``call_id``.
        TypeError: invalid ``policy_ids`` (see ``evaluate_verdicts``) or a non-``str`` group name.
    """
    policies = _policy_ids(policy_ids)
    label_by_call = _index_labels(labels)
    verdicts_by_call: defaultdict[str, list[CallVerdict]] = defaultdict(list)
    for verdict in verdicts:
        verdicts_by_call[verdict.call_id].append(verdict)
    members: defaultdict[str, list[CallLabel]] = defaultdict(list)
    for label in label_by_call.values():
        names = key(label)
        for name in {names} if isinstance(names, str) else set(names):
            if not isinstance(name, str):
                raise TypeError(f"group names must be str, got {name!r} for call {label.call_id}")
            members[name].append(label)
    return {
        name: evaluate_verdicts(
            [v for label in members[name] for v in verdicts_by_call.get(label.call_id, ())],
            members[name],
            policies,
        )
        for name in sorted(members)
    }


def _policy_ids(policy_ids: Iterable[str]) -> tuple[str, ...]:
    if isinstance(policy_ids, str):
        raise TypeError("policy_ids must be an iterable of policy ids, not a single str")
    ids = set(policy_ids)
    invalid = sorted(repr(pid) for pid in ids if not isinstance(pid, str))
    if invalid:
        raise TypeError(f"policy ids must be str, got {', '.join(invalid)}")
    return tuple(sorted(ids))


def _index_verdicts(verdicts: Iterable[CallVerdict]) -> tuple[dict[str, CallVerdict], int, int]:
    """First verdict per call (what the alert store keeps) + counts of identical / conflicting repeats."""
    first: dict[str, CallVerdict] = {}
    duplicates = conflicts = 0
    for verdict in verdicts:
        kept = first.get(verdict.call_id)
        if kept is None:
            first[verdict.call_id] = verdict
        elif kept == verdict:
            duplicates += 1
        else:
            conflicts += 1
    return first, duplicates, conflicts


def _index_labels(labels: Iterable[CallLabel]) -> dict[str, CallLabel]:
    """Labels by ``call_id``. Identical repeats collapse; conflicting ones make the ground truth ambiguous."""
    index: dict[str, CallLabel] = {}
    conflicting: set[str] = set()
    for label in labels:
        if index.setdefault(label.call_id, label) != label:
            conflicting.add(label.call_id)
    if conflicting:
        examples = ", ".join(sorted(conflicting)[:5])
        raise ValueError(f"{len(conflicting)} call_id(s) have conflicting labels, e.g. {examples}")
    return index


def _earliest_turn_by_policy(
    violations: Iterable[Violation | LabeledViolation], scored_ids: frozenset[str]
) -> dict[str, int]:
    earliest: dict[str, int] = {}
    for v in violations:
        if v.policy_id in scored_ids:
            earliest[v.policy_id] = min(v.turn_id, earliest.get(v.policy_id, v.turn_id))
    return earliest


def _outcome(predicted: bool, actual: bool) -> Outcome:
    if predicted:
        return "tp" if actual else "fp"
    return "fn" if actual else "tn"


def _proportion(correct: int, n: int) -> dict[str, Any]:
    return {
        "n": n,
        "correct": correct,
        "accuracy": ratio(correct, n),
        "accuracy_ci": wilson_interval(correct, n),
    }


def _nest(pairs: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    nested: dict[str, dict[str, int]] = {}
    for (outer, inner), count in pairs.items():
        nested.setdefault(outer, {})[inner] = count
    return nested

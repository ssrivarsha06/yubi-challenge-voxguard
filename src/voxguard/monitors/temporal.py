"""Turn-driven policy state machines (Dwyer property-specification patterns over the turn stream).

All ordering uses ``Match.position`` = ``(turn_id, start)``, a total order over the call, so events
inside one turn are processed exactly as they were spoken. Each monitor emits at most one finding per
``(policy, turn)``; matches of the same turn are merged into that single finding.

=================  ===============================================================================
type               semantics
=================  ===============================================================================
forbidden          a turn with >= 1 match -> violation at that turn; otherwise review candidates
                   -> one ``ReviewFinding`` for the turn
required_before    the first guarded match not preceded by every ``requires`` predicate -> ONE
                   violation per call, at that turn (message names the missing predicates)
forbidden_after    trigger arms (keeps the first arming position), reset disarms; a forbidden match
                   positioned after the arming position while armed -> violation at its turn
response_within    a trigger opens an obligation that ``response`` must discharge within N turns of
                   the counted speaker; expiry -> violation at the TRIGGER's turn
=================  ===============================================================================

Uncertain (review-band) ML signals only ever produce ``ReviewFinding``s and never relax a constraint:
they cannot disarm a scope, discharge an obligation or satisfy a requirement.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from voxguard.analysis import TurnAnalysis
from voxguard.detectors.base import Match
from voxguard.monitors.base import Finding
from voxguard.monitors.predicates import (
    FindingFactory,
    PolicyMonitor,
    PredicateLookup,
    ReviewCandidate,
    speaker_filter,
)
from voxguard.policy.model import (
    ForbiddenAfterParams,
    ForbiddenParams,
    RequiredBeforeParams,
    ResponseWithinParams,
)
from voxguard.schemas import Source


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _quoted(names: list[str] | tuple[str, ...]) -> str:
    return ", ".join(f"'{n}'" for n in names)


class ForbiddenMonitor(PolicyMonitor):
    """Absence: the predicate must never match."""

    __slots__ = ("_predicate",)

    def __init__(self, emit: FindingFactory, params: ForbiddenParams) -> None:
        super().__init__(emit)
        self._predicate = params.predicate

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        result = preds(self._predicate)
        if result.matches:
            message = f"'{self._predicate}' matched"
            if all(m.source is not Source.DETERMINISTIC for m in result.matches):
                message += f" (ML p={max(m.confidence for m in result.matches):.3f})"
            return [self.emit.violation(ta.turn_id, result.matches, message)]
        if result.review:
            return [self.emit.review(ta.turn_id, result.review)]
        return []


class RequiredBeforeMonitor(PolicyMonitor):
    """Precedence: every ``requires`` predicate must match strictly before any ``guarded`` match."""

    __slots__ = ("_earliest", "_guarded", "_requires", "_settled")

    def __init__(self, emit: FindingFactory, params: RequiredBeforeParams) -> None:
        super().__init__(emit)
        self._requires = tuple(dict.fromkeys(params.requires))
        self._guarded = params.guarded
        self._earliest: dict[str, tuple[int, int]] = {}
        # Fired already, or every requirement met (no later guarded match can precede them): the
        # outcome is final, so the policy stops evaluating predicates for the rest of the call.
        self._settled = False

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        if self._settled:
            return []
        for name in self._requires:
            if name not in self._earliest:
                matches = preds(name).matches
                if matches:
                    self._earliest[name] = matches[0].position
        violating = [g for g in preds(self._guarded).matches if self._missing(g.position)]
        self._settled = bool(violating) or len(self._earliest) == len(self._requires)
        if not violating:
            return []
        missing = self._missing(violating[0].position)
        message = f"'{self._guarded}' before required {_quoted(missing)}"
        return [self.emit.violation(ta.turn_id, violating, message)]

    def _missing(self, position: tuple[int, int]) -> list[str]:
        """Required predicates with no match strictly before ``position`` (in pack order)."""
        return [r for r in self._requires if not (r in self._earliest and self._earliest[r] < position)]


# Tie-break among events at the SAME position: a reset is applied before a trigger (an ambiguous
# reset can never disarm a trigger it coincides with), and a forbidden match at the arming position
# itself is not "after" it.
_RESET, _TRIGGER, _FORBIDDEN, _UNCERTAIN = range(4)


class ForbiddenAfterMonitor(PolicyMonitor):
    """Scoped absence: after ``trigger`` (until ``reset``) the ``forbidden`` predicate must not match."""

    __slots__ = ("_armed_by", "_forbidden", "_reset", "_trigger")

    def __init__(self, emit: FindingFactory, params: ForbiddenAfterParams) -> None:
        super().__init__(emit)
        self._trigger = params.trigger
        self._forbidden = params.forbidden
        self._reset = params.reset
        self._armed_by: Match | None = None

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        armed_at_start = self._armed_by is not None
        triggers: tuple[Match, ...] = ()
        if not armed_at_start:
            triggers = preds(self._trigger).matches
            if not triggers:
                return []  # unarmed and nothing arms it: resets and forbidden matches are irrelevant
        resets = preds(self._reset).matches if self._reset is not None else ()
        if armed_at_start and resets:
            triggers = preds(self._trigger).matches  # a reset in this turn may be followed by a re-arm
        forbidden = preds(self._forbidden)
        groups: tuple[Sequence[Match | ReviewCandidate], ...] = (resets, triggers, forbidden.matches, forbidden.review)
        events = sorted(
            (item.position, rank, idx) for rank, items in enumerate(groups) for idx, item in enumerate(items)
        )
        violating: list[Match] = []
        uncertain: list[ReviewCandidate] = []
        arming: Match | None = None  # the trigger in force at the first violating match
        for position, rank, idx in events:
            if rank == _RESET:
                self._armed_by = None
            elif rank == _TRIGGER:
                if self._armed_by is None:
                    self._armed_by = triggers[idx]
            elif self._armed_by is not None and position > self._armed_by.position:
                if rank == _FORBIDDEN:
                    arming = arming or self._armed_by
                    violating.append(forbidden.matches[idx])
                else:
                    uncertain.append(forbidden.review[idx])
        if arming is not None:
            message = f"'{self._forbidden}' after '{self._trigger}' (turn {arming.position[0]})"
            if self._reset is not None:
                message += f" without '{self._reset}'"
            return [self.emit.violation(ta.turn_id, violating, message)]
        if uncertain:
            return [self.emit.review(ta.turn_id, uncertain)]
        return []


@dataclass(slots=True)
class _Obligation:
    """A trigger awaiting its response. Tentative (uncertain ML trigger) when ``triggers`` is empty."""

    turn_id: int
    position: tuple[int, int]
    remaining: int
    triggers: list[Match]
    candidates: tuple[ReviewCandidate, ...] = ()

    @property
    def tentative(self) -> bool:
        return not self.triggers


def _deterministic(ob: _Obligation) -> bool:
    return any(m.source is Source.DETERMINISTIC for m in ob.triggers)


class ResponseWithinMonitor(PolicyMonitor):
    """Bounded response: a trigger must be answered by ``response`` within N counted-speaker turns.

    Per turn, in this order: (1) a response discharges every pending obligation (all of them were
    opened in earlier turns, so their triggers precede it); (2) a turn of the counted speaker counts
    against every obligation opened in an earlier turn - reaching zero is a violation at the trigger's
    turn, so a response in the N-th counted turn is still in time; (3) the trigger opens an obligation
    unless one of the same source class is pending (deterministic and ML obligations never merge). Within the trigger's own turn, a response positioned after the
    trigger discharges it immediately. An uncertain (review-band) trigger opens a *tentative*
    obligation whose expiry is a ``ReviewFinding``: the case only needs a human or the LLM judge when
    the agent did not respond anyway. At the end of the call, obligations with at least one counted
    turn elapsed expire; with none elapsed the agent never had a chance to respond.
    """

    __slots__ = ("_counted", "_noun", "_pending", "_response", "_trigger", "_within")

    def __init__(self, emit: FindingFactory, params: ResponseWithinParams) -> None:
        super().__init__(emit)
        self._trigger = params.trigger
        self._response = params.response
        self._within = params.within_turns
        self._counted = speaker_filter(params.counted_speaker)
        self._noun = "turn" if self._counted is None else f"{params.counted_speaker} turn"
        self._pending: list[_Obligation] = []

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        findings: list[Finding] = []
        if self._pending:
            if preds(self._response).matches:
                self._pending.clear()
            elif self._counted is None or ta.speaker is self._counted:
                for ob in self._pending:
                    ob.remaining -= 1
                findings.extend(
                    self._expire(ob, f"within {_plural(self._within, self._noun)} (deadline turn {ta.turn_id})")
                    for ob in self._pending
                    if ob.remaining == 0
                )
                self._pending = [ob for ob in self._pending if ob.remaining > 0]
        self._open(ta, preds)
        return findings

    def on_end(self) -> list[Finding]:
        findings: list[Finding] = [
            self._expire(
                ob, f"before the call ended ({self._within - ob.remaining} of {_plural(self._within, self._noun)})"
            )
            for ob in self._pending
            if ob.remaining < self._within
        ]
        self._pending = []
        return findings

    def _open(self, ta: TurnAnalysis, preds: PredicateLookup) -> None:
        trigger = preds(self._trigger)
        if not trigger.matches and not trigger.review:
            return
        # Hard-rule supremacy: obligations are tracked per source class, so an ML-triggered obligation
        # can never absorb (and re-attribute) a deterministic trigger - it only ever adds findings.
        matches = list(trigger.matches)
        if any(_deterministic(ob) for ob in self._pending):
            matches = []
        elif any(not ob.tentative for ob in self._pending):
            matches = [m for m in matches if m.source is Source.DETERMINISTIC]
        responses = preds(self._response).matches
        opened: _Obligation | None = None
        # Same-turn events in spoken order; at equal positions the trigger comes first and the strict
        # "trigger position < response position" test keeps the obligation open.
        events = sorted(
            [(m.position, 0, i) for i, m in enumerate(matches)]
            + [(r.position, 1, i) for i, r in enumerate(responses)]
        )
        for position, rank, idx in events:
            if rank == 0:
                if opened is None:
                    opened = _Obligation(ta.turn_id, position, self._within, [matches[idx]])
                else:
                    opened.triggers.append(matches[idx])
            elif opened is not None and opened.position < position:
                opened = None
        if opened is not None:
            self._pending.append(opened)
        elif trigger.review and not trigger.matches and not self._pending:  # tentative: nothing else pending
            first = min(c.position for c in trigger.review)
            if not any(r.position > first for r in responses):
                self._pending.append(_Obligation(ta.turn_id, first, self._within, [], trigger.review))

    def _expire(self, ob: _Obligation, detail: str) -> Finding:
        if ob.tentative:
            return self.emit.review(ob.turn_id, ob.candidates)
        message = f"'{self._trigger}' at turn {ob.turn_id} not answered by '{self._response}' {detail}"
        return self.emit.violation(ob.turn_id, ob.triggers, message)

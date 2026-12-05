"""PII numbers split across consecutive same-speaker turns ("...2341 2341" / "2346 is the rest").

The scanner keeps, per speaker, the digit run that ENDS the speaker's last turn. When the same speaker's
next turn STARTS with a digit run (at most ``MAX_GAP`` turns of the other speaker in between), the two
fragments are joined at group boundaries and checked as Aadhaar / card numbers. A join is reported only
if it is new - fragments that were already valid on their own are left to the single-turn scanner.
O(1) state and work per turn.
"""

from __future__ import annotations

from dataclasses import dataclass

from voxguard.detectors.base import Match, Span
from voxguard.detectors.pii.scanner import (
    AADHAAR,
    CARD,
    MAX_NUMBER_DIGITS,
    DigitGroup,
    analyse_run,
    classify_digits,
    first_run_bounds,
    last_run_bounds,
)
from voxguard.normalize.text import NormalizedText
from voxguard.schemas import Speaker

TAIL_WINDOW = 25
HEAD_WINDOW = 40
MAX_GAP = 2
MIN_FRAGMENT_GROUP = 4


@dataclass(slots=True)
class _Tail:
    turn_id: int
    nt: NormalizedText
    groups: tuple[DigitGroup, ...]
    gap: int = 0


def _usable_groups(nt: NormalizedText, bounds: tuple[int, int] | None, *, head: bool) -> tuple[DigitGroup, ...]:
    """Fragment groups that may join across turns: dictated identifier groups (>= 4 digits), never glued
    to letters at the joining edge (``ln4315...``) and never money amounts or dates ("22 november")."""
    if bounds is None:
        return ()
    run = analyse_run(nt.text, *bounds)
    if run.phone_prefixed or (run.sealed_left if head else run.sealed_right):
        return ()
    groups = [g for g, barred in zip(run.groups, run.barred, strict=True) if not barred]
    if not groups or any(len(g.digits) < MIN_FRAGMENT_GROUP for g in groups):
        return ()
    return tuple(groups)


class CrossTurnPiiScanner:
    """Per-call, stateful. Feed every turn in ascending turn_id order."""

    def __init__(self) -> None:
        self._tails: dict[Speaker, _Tail | None] = {Speaker.AGENT: None, Speaker.CUSTOMER: None}

    def feed(self, turn_id: int, speaker: Speaker, nt: NormalizedText) -> list[Match]:
        """Matches completed by this turn that span two turns (``note="cross_turn"``)."""
        found: list[Match] = []
        tail = self._tails[speaker]
        if tail is not None and tail.groups and tail.gap <= MAX_GAP:
            head = _usable_groups(nt, first_run_bounds(nt.text, HEAD_WINDOW), head=True)
            if head:
                match = self._join(tail, head, turn_id, nt)
                if match is not None:
                    found.append(match)
        for other, t in self._tails.items():
            if other is not speaker and t is not None:
                t.gap += 1
        self._tails[speaker] = _Tail(turn_id, nt, _usable_groups(nt, last_run_bounds(nt.text, TAIL_WINDOW), head=False))
        return found

    @staticmethod
    def _join(tail: _Tail, head: tuple[DigitGroup, ...], turn_id: int, nt: NormalizedText) -> Match | None:
        best: tuple[int, int, int, str] | None = None  # (length, i, j, kind)
        for i in range(len(tail.groups)):
            left = "".join(g.digits for g in tail.groups[i:])
            if len(left) >= MAX_NUMBER_DIGITS:
                continue
            for j in range(1, len(head) + 1):
                right = "".join(g.digits for g in head[:j])
                digits = left + right
                if len(digits) > MAX_NUMBER_DIGITS:
                    break
                kind = classify_digits(digits)
                if kind not in (AADHAAR, CARD):
                    continue
                if classify_digits(left) in (AADHAAR, CARD) or classify_digits(right) in (AADHAAR, CARD):
                    continue
                if best is None or len(digits) > best[0]:
                    best = (len(digits), i, j, kind)
        if best is None:
            return None
        _n, i, j, kind = best
        left_groups, right_groups = tail.groups[i:], head[:j]
        span_a = Span(tail.turn_id, *tail.nt.to_original_span(left_groups[0].start, left_groups[-1].end))
        span_b = Span(turn_id, *nt.to_original_span(right_groups[0].start, right_groups[-1].end))
        value = "".join(g.digits for g in (*left_groups, *right_groups))
        return Match(kind=kind, spans=(span_a, span_b), value=value, note="cross_turn")

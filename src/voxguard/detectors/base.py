"""Value objects shared by all detectors and monitors (hot path -> frozen slotted dataclasses)."""

from __future__ import annotations

from dataclasses import dataclass

from voxguard.schemas import Source


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """Half-open ``[start, end)`` over the ORIGINAL text of turn ``turn_id``."""

    turn_id: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Match:
    """A located hit produced by a detector or a predicate clause.

    ``kind``   detector/predicate kind, e.g. ``"pii.aadhaar"``, ``"regex"``, ``"ml.abuse"``
    ``spans``  one or more original-text spans (several when a PII number is split across turns)
    ``value``  canonical value (digits, amount, account id). May be sensitive: never render it raw.
    """

    kind: str
    spans: tuple[Span, ...]
    confidence: float = 1.0
    source: Source = Source.DETERMINISTIC
    value: str | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not self.spans:
            raise ValueError("a Match needs at least one span")

    @property
    def position(self) -> tuple[int, int]:
        """(turn_id, start) of the earliest span - the total order used by temporal monitors."""
        first = min(self.spans, key=lambda s: (s.turn_id, s.start))
        return (first.turn_id, first.start)

    @property
    def last_turn_id(self) -> int:
        return max(s.turn_id for s in self.spans)

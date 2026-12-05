"""Turn canonicalisation: authoritative ordering, idempotent de-duplication, data-quality warnings.

``turn_id`` (the telephony platform's sequence number) is the source of truth for ordering;
timestamps are informational because clocks skew. Identical duplicate turns (client retries) are
dropped idempotently; a duplicate ``turn_id`` with DIFFERENT content cannot be resolved safely and
rejects the whole call (-> UNPARSEABLE, never a silent guess).
"""

from __future__ import annotations

from datetime import timedelta
from itertools import pairwise

from voxguard.errors import InvalidCallError
from voxguard.schemas import CallRecord, Turn

CLOCK_SKEW_TOLERANCE = timedelta(minutes=5)
MAX_GAP_WARNINGS = 5


def _same_turn(a: Turn, b: Turn) -> bool:
    return a.speaker == b.speaker and a.text == b.text and a.ts == b.ts


def canonical_turns(record: CallRecord) -> tuple[list[Turn], list[str]]:
    """Return turns sorted by ``turn_id`` with duplicates removed, plus sorted warning codes."""
    by_id: dict[int, Turn] = {}
    duplicates = 0
    for t in record.turns:
        prev = by_id.get(t.turn_id)
        if prev is None:
            by_id[t.turn_id] = t
        elif _same_turn(prev, t):
            duplicates += 1
        else:
            raise InvalidCallError(f"conflicting duplicate turn_id {t.turn_id}")

    ordered = [by_id[k] for k in sorted(by_id)]
    warnings: set[str] = set()
    if duplicates:
        warnings.add(f"duplicate_turns_dropped:{duplicates}")
    first_seen: list[int] = []
    for t in record.turns:
        if not first_seen or first_seen[-1] != t.turn_id:
            first_seen.append(t.turn_id)
    if any(b < a for a, b in pairwise(first_seen)):
        warnings.add("turns_reordered")

    gaps = 0
    for a, b in pairwise(ordered):
        if b.turn_id - a.turn_id > 1 and gaps < MAX_GAP_WARNINGS:
            warnings.add(f"turn_gap:{a.turn_id}-{b.turn_id}")
            gaps += 1
        if b.ts < a.ts:
            warnings.add("non_monotonic_timestamps")
    if any(t.ts < record.started_at - CLOCK_SKEW_TOLERANCE for t in ordered):
        warnings.add("turn_before_call_start")
    if not ordered:
        warnings.add("empty_call")

    for key in sorted(record.model_extra or {}):
        warnings.add(f"unknown_field:call.{key}")
    for t in ordered:
        for key in sorted(t.model_extra or {}):
            warnings.add(f"unknown_field:turn.{key}")
    return ordered, sorted(warnings)

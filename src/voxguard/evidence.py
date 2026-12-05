"""Evidence excerpts with mandatory PII redaction.

Invariant ("the auditor never becomes the leak"): every excerpt is built from a turn text in which
all detected PII and full account identifiers are masked first, keeping only the last 4
alphanumerics of each span (standard masking). Raw values never reach alerts, reports or the LLM.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from voxguard.detectors.base import Span
from voxguard.schemas import CALL_LEVEL_TURN, EvidenceSpan

if TYPE_CHECKING:
    from voxguard.analysis import TurnAnalysis

MASK = "*"
OPEN, CLOSE = "[[", "]]"


def redact_text(text: str, spans: Iterable[tuple[int, int]], *, keep_last: int = 4) -> str:
    """Mask alphanumerics inside each span except the last ``keep_last`` of that span."""
    chars = list(text)
    for start, end in spans:
        start, end = max(0, start), min(len(chars), end)
        idx = [i for i in range(start, end) if chars[i].isalnum()]
        for i in idx[: max(0, len(idx) - keep_last)]:
            chars[i] = MASK
    return "".join(chars)


def build_evidence(
    spans: Sequence[Span],
    turns: Mapping[int, TurnAnalysis],
    context_chars: int = 40,
) -> tuple[EvidenceSpan, ...]:
    """One redacted ``EvidenceSpan`` per span (deduplicated, sorted by position)."""
    out: list[EvidenceSpan] = []
    # Cross-turn PII lives in the turn that completed it but has fragments in earlier turns.
    foreign: dict[int, list[tuple[int, int]]] = {}
    for analysis in turns.values():
        for m in analysis.pii:
            for s in m.spans:
                if s.turn_id != analysis.turn_id:
                    foreign.setdefault(s.turn_id, []).append((s.start, s.end))
    for span in sorted(set(spans), key=lambda s: (s.turn_id, s.start, s.end)):
        ta = turns.get(span.turn_id)
        if ta is None:
            raise KeyError(f"evidence references unknown turn {span.turn_id}")
        text = ta.text
        if not (0 <= span.start <= span.end <= len(text)):
            raise ValueError(f"evidence span {span} out of bounds for turn {span.turn_id}")
        redacted = redact_text(redact_text(text, foreign.get(span.turn_id, ()), keep_last=0), ta.redaction_spans())
        ws = max(0, span.start - context_chars)
        we = min(len(text), span.end + context_chars)
        excerpt = (
            ("..." if ws > 0 else "")
            + redacted[ws : span.start]
            + OPEN
            + redacted[span.start : span.end]
            + CLOSE
            + redacted[span.end : we]
            + ("..." if we < len(text) else "")
        )
        out.append(EvidenceSpan(turn_id=span.turn_id, start=span.start, end=span.end, excerpt=excerpt))
    return tuple(out)


def call_level_evidence(description: str) -> tuple[EvidenceSpan, ...]:
    return (EvidenceSpan(turn_id=CALL_LEVEL_TURN, start=0, end=0, excerpt=description),)

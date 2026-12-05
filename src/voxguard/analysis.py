"""Per-turn analysis record and the per-call context handed to monitors.

The engine builds one ``TurnAnalysis`` per turn (normalisation + PII + amounts + account refs +
ML scores) exactly once; every monitor reads from it. Monitors never re-run detectors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from voxguard.detectors.base import Match, Span
from voxguard.normalize.text import NormalizedText
from voxguard.schemas import Borrower, CallMeta, EvidenceSpan, Speaker, Turn


@dataclass(frozen=True, slots=True)
class AmountMention:
    span: Span
    value: Decimal
    raw: str  # normalised surface form, e.g. "rs. 12,500" / "1.25 lakh"


@dataclass(frozen=True, slots=True)
class AccountRef:
    span: Span
    kind: Literal["full", "masked"]
    value: str  # "LN0123456789" for full ids, "6789" (last four digits) for masked references


@dataclass(frozen=True, slots=True)
class TurnAnalysis:
    turn: Turn
    nt: NormalizedText
    pii: tuple[Match, ...] = ()  # single-turn PII + cross-turn PII completed in this turn
    amounts: tuple[AmountMention, ...] = ()
    account_refs: tuple[AccountRef, ...] = ()
    ml_scores: Mapping[str, float] = field(default_factory=dict)  # label -> calibrated P(label)

    @property
    def turn_id(self) -> int:
        return self.turn.turn_id

    @property
    def speaker(self) -> Speaker:
        return self.turn.speaker

    @property
    def text(self) -> str:
        return self.turn.text

    def redaction_spans(self) -> list[tuple[int, int]]:
        """Original-text spans in THIS turn that must never be rendered raw."""
        out = [(s.start, s.end) for m in self.pii for s in m.spans if s.turn_id == self.turn_id]
        out.extend((r.span.start, r.span.end) for r in self.account_refs if r.kind == "full")
        return out


@dataclass(frozen=True, slots=True)
class ReviewFinding:
    """Uncertain-band ML signal for a policy; the router decides (LLM judge / human review)."""

    policy_id: str
    turn_id: int
    detector: str
    probability: float
    spans: tuple[Span, ...]


@dataclass(frozen=True, slots=True)
class WarningFinding:
    """Non-violation data-quality / coverage signal, e.g. ``ledger_missing:B-0001``."""

    code: str


@dataclass(slots=True)
class CallContext:
    """Mutable per-call state shared by the engine and the call's monitors."""

    meta: CallMeta
    borrower: Borrower | None
    turns: dict[int, TurnAnalysis] = field(default_factory=dict)
    evidence_context_chars: int = 40

    def evidence(self, spans: Sequence[Span]) -> tuple[EvidenceSpan, ...]:
        from voxguard.evidence import build_evidence

        return build_evidence(spans, self.turns, self.evidence_context_chars)

    def call_evidence(self, description: str) -> tuple[EvidenceSpan, ...]:
        from voxguard.evidence import call_level_evidence

        return call_level_evidence(description)

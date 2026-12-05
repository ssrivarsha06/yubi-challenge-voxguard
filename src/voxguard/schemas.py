"""Canonical data contracts shared by every VoxGuard component.

Input side  : ``Turn``, ``CallMeta``, ``CallRecord`` (what the telephony / voice-agent platform emits)
Ledger side : ``LoanAccount``, ``Borrower`` (the lender's system of record, used for grounding)
Output side : ``EvidenceSpan``, ``Violation``, ``ReviewItem``, ``CallVerdict``
Ground truth: ``LabeledViolation``, ``CallLabel``, ``TurnExample`` (synthetic data only, never seen by the engine)

Conventions
-----------
* Timestamps must be timezone-aware. A naive timestamp is rejected (-> UNPARSEABLE), because a
  calling-hours rule evaluated on an ambiguous clock is not an enforceable rule.
* Money is ``Decimal`` end to end. Floats never touch an amount.
* Character offsets are Python ``str`` indices into the ORIGINAL turn text, half-open ``[start, end)``.
* ``turn_id == CALL_LEVEL_TURN (-1)`` marks call-level findings (calling hours, frequency cap).
  ``-1`` is used instead of NULL on purpose: SQL UNIQUE constraints treat NULLs as distinct, which
  would silently allow duplicate call-level alerts.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from voxguard.canonical import canonical_json

MAX_TURN_CHARS = 20_000
MAX_TURNS = 2_000
CALL_LEVEL_TURN = -1
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$"


# --------------------------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------------------------
class Speaker(StrEnum):
    AGENT = "agent"
    CUSTOMER = "customer"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {Severity.LOW: 1, Severity.MEDIUM: 2, Severity.HIGH: 3, Severity.CRITICAL: 4}


def max_severity(items: Iterable[Severity]) -> Severity | None:
    best: Severity | None = None
    for s in items:
        if best is None or s.rank > best.rank:
            best = s
    return best


class Action(StrEnum):
    LOG = "log"
    FLAG_FOR_REVIEW = "flag_for_review"
    ALERT = "alert"
    BLOCK_DIAL = "block_dial"
    TERMINATE_CALL = "terminate_call"

    @property
    def rank(self) -> int:
        return _ACTION_RANK[self]


_ACTION_RANK = {
    Action.LOG: 1,
    Action.FLAG_FOR_REVIEW: 2,
    Action.ALERT: 3,
    Action.BLOCK_DIAL: 4,
    Action.TERMINATE_CALL: 5,
}


class VerdictStatus(StrEnum):
    PASS = "PASS"
    REVIEW = "REVIEW"  # no confirmed violation, but an uncertain ML finding needs a human
    VIOLATION = "VIOLATION"
    UNPARSEABLE = "UNPARSEABLE"  # input rejected by validation - still produces a verdict
    ERROR = "ERROR"  # engine failure on a valid input - fail closed (routed to review)


class Source(StrEnum):
    """Who asserted a violation. Deterministic findings can never be overridden by ML/LLM."""

    DETERMINISTIC = "deterministic"
    ML = "ml"
    LLM = "llm"


class PolicyType(StrEnum):
    FORBIDDEN = "forbidden"  # Dwyer pattern: Absence
    REQUIRED_BEFORE = "required_before"  # Precedence
    FORBIDDEN_AFTER = "forbidden_after"  # Absence after a trigger (scoped absence)
    RESPONSE_WITHIN = "response_within"  # Bounded response
    TIME_WINDOW = "time_window"  # call-level
    RATE_LIMIT = "rate_limit"  # cross-call, stateful
    GROUNDING = "grounding"  # ledger-backed fact checking


# --------------------------------------------------------------------------------------------
# Input contracts
# --------------------------------------------------------------------------------------------
class Turn(BaseModel):
    """One utterance. ``turn_id`` (the platform's sequence number) is the authoritative order."""

    model_config = ConfigDict(frozen=True, extra="allow")

    turn_id: int = Field(ge=0, le=1_000_000)
    speaker: Speaker
    text: str = Field(max_length=MAX_TURN_CHARS)
    ts: AwareDatetime
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class CallMeta(BaseModel):
    """Call-level metadata, known when the call is dialled (before any turn exists)."""

    model_config = ConfigDict(frozen=True, extra="allow")

    call_id: str = Field(pattern=ID_PATTERN)
    borrower_id: str = Field(pattern=ID_PATTERN)
    agent_id: str = Field(pattern=ID_PATTERN)
    campaign: str = Field(default="collections", max_length=64)
    direction: Literal["outbound", "inbound"] = "outbound"
    started_at: AwareDatetime
    customer_tz: str = Field(max_length=64)
    language: str = Field(default="en-IN", max_length=16)
    # RBI's 2027 recovery-conduct directions allow out-of-hours contact only when the borrower
    # explicitly asked for / authorised it. The platform records that consent here.
    borrower_authorized_callback: bool = False

    @field_validator("customer_tz")
    @classmethod
    def _valid_iana_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown IANA time zone {v!r}") from exc
        return v

    def zone(self) -> ZoneInfo:
        return ZoneInfo(self.customer_tz)


class CallRecord(CallMeta):
    """A complete (post-call) record: metadata plus every turn. Turns may arrive in any order."""

    turns: list[Turn] = Field(default_factory=list, max_length=MAX_TURNS)

    def meta(self) -> CallMeta:
        data = self.model_dump(exclude={"turns"})
        return CallMeta.model_validate(data)


# --------------------------------------------------------------------------------------------
# Ledger (system of record) contracts
# --------------------------------------------------------------------------------------------
class LoanAccount(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: str = Field(pattern=r"^LN\d{10}$")
    lender: str
    product: str
    emi_amount: Decimal = Field(ge=0)
    outstanding: Decimal = Field(ge=0)
    overdue_amount: Decimal = Field(ge=0)
    late_fee: Decimal = Field(default=Decimal("0"), ge=0)
    minimum_due: Decimal | None = Field(default=None, ge=0)
    due_date: date
    settlement_offers: tuple[Decimal, ...] = ()


class Borrower(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    borrower_id: str = Field(pattern=ID_PATTERN)
    name: str
    preferred_language: str = "en-IN"
    accounts: tuple[LoanAccount, ...] = Field(min_length=1)


# --------------------------------------------------------------------------------------------
# Output contracts
# --------------------------------------------------------------------------------------------
class EvidenceSpan(BaseModel):
    """Points at ``[start, end)`` of turn ``turn_id``'s original text. ``excerpt`` is PII-redacted.

    For call-level findings ``turn_id == -1``, ``start == end == 0`` and the excerpt describes the
    metadata that triggered the finding.
    """

    model_config = ConfigDict(frozen=True)

    turn_id: int
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    excerpt: str


class Violation(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_id: str
    policy_name: str
    policy_type: PolicyType
    severity: Severity
    action: Action
    source: Source
    detector: str
    confidence: float = Field(ge=0.0, le=1.0)
    turn_id: int
    evidence: tuple[EvidenceSpan, ...]
    message: str


class ReviewItem(BaseModel):
    """An uncertain-band ML finding the cascade could not settle (no judge, or the judge abstained)."""

    model_config = ConfigDict(frozen=True)

    policy_id: str
    turn_id: int
    detector: str
    probability: float = Field(ge=0.0, le=1.0)
    reason: str
    evidence: tuple[EvidenceSpan, ...]


class CallVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    call_id: str
    status: VerdictStatus
    max_severity: Severity | None = None
    violations: tuple[Violation, ...] = ()
    review_items: tuple[ReviewItem, ...] = ()
    actions: tuple[Action, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None
    engine_version: str
    policy_fingerprint: str
    model_fingerprint: str | None = None

    def canonical_json(self) -> str:
        return canonical_json(self.model_dump(mode="json"))


# --------------------------------------------------------------------------------------------
# Ground truth (synthetic data generator only)
# --------------------------------------------------------------------------------------------
class LabeledViolation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_id: str
    turn_id: int  # CALL_LEVEL_TURN for call-level policies


class CallLabel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    split: str
    scenario: str
    family: str
    violations: tuple[LabeledViolation, ...] = ()
    expected_status: VerdictStatus | None = None  # set for corrupted inputs (UNPARSEABLE)
    adversarial: tuple[str, ...] = ()  # perturbation tags applied to this call


class TurnExample(BaseModel):
    """Turn-level training/eval example for the ML layer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    turn_id: int
    speaker: Speaker
    text: str
    labels: dict[str, int]  # e.g. {"abuse": 1} for agent turns, {"distress": 0} for customer turns
    family: str
    split: str

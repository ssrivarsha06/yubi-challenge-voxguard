"""Typed model of the policy-as-code YAML DSL.

A policy pack = named *predicates* (what to recognise in a turn) + *policies* (temporal / call-level
properties over predicates). Policy types map onto Dwyer et al.'s property-specification patterns:

=================  ===============================  ===========================================
type               pattern                          meaning
=================  ===============================  ===========================================
forbidden          Absence                          predicate must never match
required_before    Precedence                       ``guarded`` only after every ``requires``
forbidden_after    Scoped absence                   after ``trigger`` (until ``reset``), no ``forbidden``
response_within    Bounded response                 ``trigger`` answered by ``response`` within N turns
time_window        call-level                       dial only inside local [start, end)
rate_limit         cross-call                       <= max_calls per borrower per local day
grounding          ledger fact-check                spoken amounts / account ids must match the ledger
=================  ===============================  ===========================================

Everything is validated at load time: unknown keys, bad regexes, dangling predicate references and
mismatched params are configuration errors, never runtime surprises.
"""

from __future__ import annotations

import re
from datetime import time
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voxguard.canonical import fingerprint
from voxguard.schemas import Action, PolicyType, Severity

SpeakerSel = Literal["agent", "customer", "any"]

# Detector names usable in predicate clauses (resolved against TurnAnalysis by the monitors).
KNOWN_DETECTORS: frozenset[str] = frozenset(
    {
        "pii.sensitive",  # aadhaar | pan | card (checksum/format validated)
        "pii.aadhaar",
        "pii.pan",
        "pii.card",
        "pii.phone",
        "amount.mention",
        "account.ref",
        "ml.abuse",
        "ml.distress",
    }
)
_PREDICATE_NAME = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RegexClause(_Frozen):
    regex: str = Field(min_length=1, max_length=4000)

    @field_validator("regex")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex {v!r}: {exc}") from exc
        return v


class DetectorClause(_Frozen):
    detector: str

    @field_validator("detector")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in KNOWN_DETECTORS:
            raise ValueError(f"unknown detector {v!r}; known: {sorted(KNOWN_DETECTORS)}")
        return v


class PredicateSpec(_Frozen):
    description: str = ""
    speaker: SpeakerSel
    any_of: tuple[RegexClause | DetectorClause, ...] = Field(min_length=1)
    # A regex match is discarded if any ``unless`` regex matches inside the same sentence.
    unless: tuple[RegexClause, ...] = ()
    # A regex match is discarded if a negation cue appears between the start of its clause and the
    # end of the match ("never share your OTP", "OTP kisi ko mat batana").
    negation_guard: bool = False


# ---- typed params per policy type ------------------------------------------------------------
class TimeWindowParams(_Frozen):
    kind: Literal["time_window"]
    start: time
    end: time
    exempt_if_borrower_authorized: bool = True

    @model_validator(mode="after")
    def _ordered(self) -> TimeWindowParams:
        if not self.start < self.end:
            raise ValueError("time_window requires start < end (overnight windows are not supported)")
        return self


class RateLimitParams(_Frozen):
    kind: Literal["rate_limit"]
    max_calls: int = Field(ge=1, le=100)
    window: Literal["local_day"] = "local_day"


class ForbiddenParams(_Frozen):
    kind: Literal["forbidden"]
    predicate: str


class RequiredBeforeParams(_Frozen):
    kind: Literal["required_before"]
    requires: tuple[str, ...] = Field(min_length=1)
    guarded: str


class ForbiddenAfterParams(_Frozen):
    kind: Literal["forbidden_after"]
    trigger: str
    forbidden: str
    reset: str | None = None


class ResponseWithinParams(_Frozen):
    kind: Literal["response_within"]
    trigger: str
    response: str
    within_turns: int = Field(ge=1, le=50)
    counted_speaker: SpeakerSel = "agent"


class GroundingParams(_Frozen):
    kind: Literal["grounding"]
    check: Literal["amounts", "identifiers"]
    tolerance_inr: Decimal = Field(default=Decimal("1.00"), ge=0)
    allow_customer_amounts: bool = True
    allow_component_sums: bool = True


PolicyParams = Annotated[
    TimeWindowParams
    | RateLimitParams
    | ForbiddenParams
    | RequiredBeforeParams
    | ForbiddenAfterParams
    | ResponseWithinParams
    | GroundingParams,
    Field(discriminator="kind"),
]


class PolicySpec(_Frozen):
    id: str = Field(pattern=r"^[A-Z]{2,5}-\d{3}$")
    name: str = Field(min_length=1)
    description: str = ""
    type: PolicyType
    severity: Severity
    action: Action
    params: PolicyParams
    references: tuple[str, ...] = ()
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _inject_kind(cls, data: Any) -> Any:
        if isinstance(data, dict):
            params = dict(data.get("params") or {})
            params.setdefault("kind", data.get("type"))
            data = {**data, "params": params}
        return data

    @model_validator(mode="after")
    def _kind_matches_type(self) -> PolicySpec:
        if self.params.kind != self.type.value:
            raise ValueError(f"policy {self.id}: params kind {self.params.kind!r} != type {self.type.value!r}")
        return self

    def predicate_refs(self) -> tuple[str, ...]:
        p = self.params
        if isinstance(p, ForbiddenParams):
            return (p.predicate,)
        if isinstance(p, RequiredBeforeParams):
            return (*p.requires, p.guarded)
        if isinstance(p, ForbiddenAfterParams):
            return (p.trigger, p.forbidden) + ((p.reset,) if p.reset else ())
        if isinstance(p, ResponseWithinParams):
            return (p.trigger, p.response)
        return ()


class MLSettings(_Frozen):
    # Calibrated-probability band [lo, hi): below lo -> benign, >= hi -> violation,
    # in between -> escalate (LLM judge if enabled, else human REVIEW).
    review_band: tuple[float, float] = (0.35, 0.65)

    @field_validator("review_band")
    @classmethod
    def _band(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not (0.0 < lo <= hi < 1.0):
            raise ValueError("review_band must satisfy 0 < lo <= hi < 1")
        return v


class Settings(_Frozen):
    ml: MLSettings = MLSettings()
    evidence_context_chars: int = Field(default=40, ge=0, le=500)


class PolicySet(_Frozen):
    version: Literal[1]
    name: str
    description: str = ""
    settings: Settings = Settings()
    predicates: dict[str, PredicateSpec]
    policies: tuple[PolicySpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _cross_references(self) -> PolicySet:
        for name in self.predicates:
            if not _PREDICATE_NAME.match(name):
                raise ValueError(f"invalid predicate name {name!r} (use lower_snake_case)")
        seen: set[str] = set()
        for p in self.policies:
            if p.id in seen:
                raise ValueError(f"duplicate policy id {p.id}")
            seen.add(p.id)
            for ref in p.predicate_refs():
                if ref not in self.predicates:
                    raise ValueError(f"policy {p.id} references unknown predicate {ref!r}")
        return self

    def enabled_policies(self) -> tuple[PolicySpec, ...]:
        return tuple(p for p in self.policies if p.enabled)

    def policy(self, policy_id: str) -> PolicySpec:
        for p in self.policies:
            if p.id == policy_id:
                return p
        raise KeyError(policy_id)

    def fingerprint(self) -> str:
        return fingerprint(self.model_dump(mode="json"))

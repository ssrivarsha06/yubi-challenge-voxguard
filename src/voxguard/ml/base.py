"""Interfaces of the ML layer (implemented in ``voxguard.ml.classifier`` / ``voxguard.ml.judge``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from voxguard.schemas import Speaker

# Which speaker's turns each ML label is defined on.
LABEL_SPEAKER: dict[str, Speaker] = {"abuse": Speaker.AGENT, "distress": Speaker.CUSTOMER}


@runtime_checkable
class TurnScorer(Protocol):
    """Calibrated per-turn probability model."""

    @property
    def labels(self) -> tuple[str, ...]: ...

    def predict_proba(self, label: str, normalized_texts: Sequence[str]) -> list[float]:
        """Calibrated P(label = 1) for each text. Inputs are ``normalize(text).text`` strings."""
        ...

    def fingerprint(self) -> str: ...


class JudgeRequest(BaseModel):
    """Everything the LLM judge sees. Texts are PII-REDACTED before they leave the process."""

    model_config = ConfigDict(frozen=True)

    policy_id: str
    policy_name: str
    policy_description: str
    detector: str
    probability: float
    turn_id: int
    speaker: Speaker
    turn_text: str
    context: tuple[tuple[str, str], ...] = ()  # (speaker, redacted text) of up to 4 previous turns


class JudgeDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    verdict: Literal["violation", "compliant", "abstain"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    judge: str


@runtime_checkable
class Judge(Protocol):
    name: str

    def decide(self, request: JudgeRequest) -> JudgeDecision: ...

"""Integration-test helpers: seeded corpora, fake scorers/judges and engine builders."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from functools import cache, lru_cache
from pathlib import Path

from voxguard.datagen import OOT_FAMILIES, GenConfig, generate, write_dataset
from voxguard.detectors.pii.checksums import is_valid_aadhaar, is_valid_card
from voxguard.engine import AuditEngine
from voxguard.ml.base import JudgeDecision, JudgeRequest
from voxguard.policy import load_policy_set
from voxguard.policy.model import PolicySet

from .conftest import DEFAULT_POLICIES


class FakeScorer:
    """Deterministic pseudo-random calibrated scorer (hash of seed/label/text -> [0, 1))."""

    labels = ("abuse", "distress")

    def __init__(self, seed: int = 0, override: Callable[[str, str], float | None] | None = None):
        self.seed = seed
        self.override = override

    def _p(self, label: str, text: str) -> float:
        if self.override is not None:
            forced = self.override(label, text)
            if forced is not None:
                return forced
        h = hashlib.sha256(f"{self.seed}|{label}|{text}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64

    def predict_proba(self, label: str, normalized_texts: Sequence[str]) -> list[float]:
        return [self._p(label, t) for t in normalized_texts]

    def fingerprint(self) -> str:
        return f"fake-scorer-{self.seed}"


class ConstantJudge:
    """Judge that always returns the same verdict (for supremacy / cascade tests)."""

    def __init__(self, verdict: str, name: str = "constant"):
        self.verdict = verdict
        self.name = name
        self.requests: list[JudgeRequest] = []

    def decide(self, request: JudgeRequest) -> JudgeDecision:
        self.requests.append(request)
        return JudgeDecision(verdict=self.verdict, confidence=0.9, rationale="scripted", judge=self.name)


@cache
def policies() -> PolicySet:
    return load_policy_set(DEFAULT_POLICIES)


@lru_cache(maxsize=8)
def corpus(
    seed: int = 11,
    n_calls: int = 240,
    families: tuple[str, ...] = OOT_FAMILIES,
    corrupt_rate: float = 0.03,
    adversarial_rate: float = 0.4,
):
    return generate(
        GenConfig(
            seed=seed,
            n_calls=n_calls,
            split="test",
            families=families,
            n_borrowers=60,
            n_days=5,
            corrupt_rate=corrupt_rate,
            adversarial_rate=adversarial_rate,
        )
    )


def engine_for(ds, scorer=None, judge=None, policy_set: PolicySet | None = None) -> AuditEngine:
    return AuditEngine(policy_set or policies(), ds.ledger, scorer=scorer, judge=judge)


def dataset_lines(ds, tmp_dir: Path) -> list[bytes]:
    """The calls.jsonl lines exactly as written by the generator (valid + corrupted)."""
    paths = write_dataset(ds, tmp_dir)
    return paths["calls"].read_bytes().splitlines()


_DIGIT_RUN = re.compile(r"\d(?:[\d \-.,/]*\d)?")


def secret_values(calls) -> set[str]:
    """Every sensitive identifier present in the INPUT transcripts (as the detector sees them)."""
    from voxguard.detectors.pii import SENSITIVE_KINDS, find_pii
    from voxguard.normalize import normalize

    out: set[str] = set()
    for call in calls:
        for t in call.turns:
            for m in find_pii(normalize(t.text), t.turn_id):
                if m.kind in SENSITIVE_KINDS and m.value:
                    out.add(m.value.lower())
    return out


def leaked_identifiers(text: str, secrets: set[str]) -> list[str]:
    """Secrets that appear in ``text`` (digit secrets matched across any separators, PANs as tokens)."""
    found: list[str] = []
    digit_secrets = [s for s in secrets if s.isdigit()]
    for m in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        found.extend(s for s in digit_secrets if s in digits)
    lowered = text.lower()
    found.extend(s for s in secrets if not s.isdigit() and s in lowered)
    return found


def assert_valid_identifiers_checksum(values: Iterable[str]) -> None:
    for v in values:
        assert is_valid_aadhaar(v) or is_valid_card(v) or not v.isdigit(), v


def violation_keys(verdict, *, source: str | None = None) -> set[tuple[str, int]]:
    return {
        (v.policy_id, v.turn_id)
        for v in verdict.violations
        if source is None or v.source.value == source
    }


def by_id(verdicts: Iterable) -> dict:
    return {v.call_id: v for v in verdicts}

"""Picklable engine construction (worker processes rebuild an identical engine from paths)."""

from __future__ import annotations

from dataclasses import dataclass

from voxguard.engine.session import AuditEngine
from voxguard.ledger import Ledger
from voxguard.policy import load_policy_set


@dataclass(frozen=True)
class EngineSpec:
    policies: str
    ledger: str
    model_dir: str | None = None
    judge: str = "none"

    def __call__(self) -> AuditEngine:
        scorer = None
        if self.model_dir:
            from voxguard.ml import TurnClassifier

            scorer = TurnClassifier.load(self.model_dir)
        judge = None
        if self.judge != "none":
            from voxguard.ml import make_judge

            judge = make_judge(self.judge)
        return AuditEngine(load_policy_set(self.policies), Ledger.from_json(self.ledger), scorer=scorer, judge=judge)

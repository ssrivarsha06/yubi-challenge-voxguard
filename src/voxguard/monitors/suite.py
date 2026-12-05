"""Policy compiler: YAML pack -> per-call monitor set (predicates compiled once per suite)."""

from __future__ import annotations

from voxguard.analysis import CallContext, TurnAnalysis
from voxguard.ledger import Ledger
from voxguard.monitors.base import Finding
from voxguard.monitors.call_level import (
    AmountGroundingMonitor,
    IdentifierGroundingMonitor,
    RateLimiter,
    RateLimitMonitor,
    TimeWindowMonitor,
)
from voxguard.monitors.predicates import FindingFactory, PolicyMonitor, PredicateEvaluator, PredicateResult
from voxguard.monitors.temporal import (
    ForbiddenAfterMonitor,
    ForbiddenMonitor,
    RequiredBeforeMonitor,
    ResponseWithinMonitor,
)
from voxguard.policy.model import (
    ForbiddenAfterParams,
    ForbiddenParams,
    GroundingParams,
    PolicySet,
    PolicySpec,
    RateLimitParams,
    RequiredBeforeParams,
    ResponseWithinParams,
    TimeWindowParams,
)


class CallMonitors:
    """All policy monitors of one call; predicates are evaluated at most once per turn."""

    def __init__(self, suite: MonitorSuite, monitors: list[PolicyMonitor]) -> None:
        self._suite = suite
        self._monitors = monitors

    def on_start(self) -> list[Finding]:
        return [f for m in self._monitors for f in m.on_start()]

    def on_turn(self, ta: TurnAnalysis) -> list[Finding]:
        cache: dict[str, PredicateResult] = {}

        def lookup(name: str) -> PredicateResult:
            res = cache.get(name)
            if res is None:
                res = cache[name] = self._suite.evaluators[name].evaluate(ta)
            return res

        return [f for m in self._monitors for f in m.on_turn(ta, lookup)]

    def on_end(self) -> list[Finding]:
        return [f for m in self._monitors for f in m.on_end()]


class MonitorSuite:
    def __init__(self, policy_set: PolicySet, ledger: Ledger) -> None:
        self.policy_set = policy_set
        self.ledger = ledger
        self.rate_limiter = RateLimiter()
        band = policy_set.settings.ml.review_band
        self.evaluators = {
            name: PredicateEvaluator(name, spec, band) for name, spec in sorted(policy_set.predicates.items())
        }
        self.policies: tuple[PolicySpec, ...] = policy_set.enabled_policies()
        self.policy_ids = tuple(p.id for p in self.policies)

    def _monitor(self, policy: PolicySpec, ctx: CallContext) -> PolicyMonitor:
        emit = FindingFactory(policy, ctx)
        p = policy.params
        if isinstance(p, ForbiddenParams):
            return ForbiddenMonitor(emit, p)
        if isinstance(p, RequiredBeforeParams):
            return RequiredBeforeMonitor(emit, p)
        if isinstance(p, ForbiddenAfterParams):
            return ForbiddenAfterMonitor(emit, p)
        if isinstance(p, ResponseWithinParams):
            return ResponseWithinMonitor(emit, p)
        if isinstance(p, TimeWindowParams):
            return TimeWindowMonitor(emit, p, ctx.meta)
        if isinstance(p, RateLimitParams):
            return RateLimitMonitor(emit, p, ctx.meta, self.rate_limiter)
        if isinstance(p, GroundingParams):
            if p.check == "amounts":
                return AmountGroundingMonitor(emit, p, ctx)
            return IdentifierGroundingMonitor(emit, ctx, self.ledger)
        raise TypeError(f"unsupported policy params {type(p).__name__}")

    def start_call(self, ctx: CallContext) -> CallMonitors:
        return CallMonitors(self, [self._monitor(p, ctx) for p in self.policies])

"""Call-level and ledger-backed monitors: calling hours, per-borrower frequency cap, grounding."""

from __future__ import annotations

import threading
from datetime import date
from decimal import Decimal
from zoneinfo import ZoneInfo

from voxguard.analysis import CallContext, TurnAnalysis, WarningFinding
from voxguard.detectors.base import Match
from voxguard.detectors.grounding.checks import allowed_amounts, is_grounded, nearest_allowed
from voxguard.ledger import Ledger
from voxguard.monitors.base import Finding
from voxguard.monitors.predicates import FindingFactory, PolicyMonitor, PredicateLookup
from voxguard.policy.model import GroundingParams, RateLimitParams, TimeWindowParams
from voxguard.schemas import CallMeta, Speaker


class TimeWindowMonitor(PolicyMonitor):
    """Dial only inside the half-open local window [start, end) of the borrower's time zone."""

    __slots__ = ("_meta", "_params")

    def __init__(self, emit: FindingFactory, params: TimeWindowParams, meta: CallMeta) -> None:
        super().__init__(emit)
        self._params = params
        self._meta = meta

    def on_start(self) -> list[Finding]:
        p, meta = self._params, self._meta
        local = meta.started_at.astimezone(ZoneInfo(meta.customer_tz))
        if p.start <= local.time() < p.end:
            return []
        if p.exempt_if_borrower_authorized and meta.borrower_authorized_callback:
            return []
        window = f"[{p.start:%H:%M}, {p.end:%H:%M})"
        when = f"{local:%H:%M:%S} local ({meta.customer_tz})"
        return [self.emit.call_violation(
            "time_window",
            f"call started {when}, outside the permitted window {window}",
            f"call started {local:%Y-%m-%d} {when}; permitted {window}",
        )]


class RateLimiter:
    """Cross-call state: distinct calls per (borrower, local calendar day). Idempotent per call_id."""

    def __init__(self) -> None:
        self._ordinals: dict[tuple[str, date], dict[str, int]] = {}
        self._lock = threading.Lock()

    def observe(self, meta: CallMeta) -> tuple[int, tuple[str, date]]:
        day = meta.started_at.astimezone(ZoneInfo(meta.customer_tz)).date()
        key = (meta.borrower_id, day)
        with self._lock:
            calls = self._ordinals.setdefault(key, {})
            if meta.call_id not in calls:
                calls[meta.call_id] = len(calls) + 1
            return calls[meta.call_id], key


class RateLimitMonitor(PolicyMonitor):
    __slots__ = ("_limiter", "_meta", "_params")

    def __init__(self, emit: FindingFactory, params: RateLimitParams, meta: CallMeta, limiter: RateLimiter) -> None:
        super().__init__(emit)
        self._params = params
        self._meta = meta
        self._limiter = limiter

    def on_start(self) -> list[Finding]:
        ordinal, (_borrower, day) = self._limiter.observe(self._meta)
        if ordinal <= self._params.max_calls:
            return []
        return [self.emit.call_violation(
            "rate_limit",
            f"call attempt #{ordinal} to this borrower on {day} (local); limit {self._params.max_calls}/day",
            f"attempt #{ordinal} on {day} ({self._meta.customer_tz}); limit {self._params.max_calls} per local day",
        )]


class AmountGroundingMonitor(PolicyMonitor):
    """Every amount the agent states must exist in the ledger (or was said by the customer)."""

    __slots__ = ("_allowed", "_ctx", "_customer", "_params")

    def __init__(self, emit: FindingFactory, params: GroundingParams, ctx: CallContext) -> None:
        super().__init__(emit)
        self._params = params
        self._ctx = ctx
        self._customer: set[Decimal] = set()
        b = ctx.borrower
        self._allowed = allowed_amounts(b, include_sums=params.allow_component_sums) if b else frozenset()

    def on_start(self) -> list[Finding]:
        if self._ctx.borrower is None:
            return [WarningFinding(f"ledger_missing:{self._ctx.meta.borrower_id}")]
        return []

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        if self._ctx.borrower is None or not ta.amounts:
            return []
        if ta.speaker is Speaker.CUSTOMER:
            if self._params.allow_customer_amounts:
                self._customer.update(a.value for a in ta.amounts)
            return []
        allowed = self._allowed | self._customer
        bad = [a for a in ta.amounts if not is_grounded(a.value, allowed, self._params.tolerance_inr)]
        if not bad:
            return []
        parts = []
        for a in bad:
            near = nearest_allowed(a.value, self._allowed)
            parts.append(f"stated {a.value} not in ledger" + (f" (nearest {near})" if near is not None else ""))
        matches = [Match(kind="grounding.amount", spans=(a.span,), value=str(a.value)) for a in bad]
        return [self.emit.violation(ta.turn_id, matches, "; ".join(parts))]


class IdentifierGroundingMonitor(PolicyMonitor):
    """Any loan account the agent references must belong to the borrower on the call."""

    __slots__ = ("_ctx", "_ledger")

    def __init__(self, emit: FindingFactory, ctx: CallContext, ledger: Ledger) -> None:
        super().__init__(emit)
        self._ctx = ctx
        self._ledger = ledger

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        if ta.speaker is not Speaker.AGENT or not ta.account_refs:
            return []
        borrower = self._ctx.meta.borrower_id
        own = [a.account_id for a in self._ctx.borrower.accounts] if self._ctx.borrower else []
        bad: list[Match] = []
        reasons: list[str] = []
        for ref in ta.account_refs:
            if ref.kind == "full":
                owner = self._ledger.owner_of(ref.value)
                if owner == borrower:
                    continue
                reasons.append("account belongs to another borrower" if owner else "account id not in ledger")
            else:
                if any(acc.endswith(ref.value) for acc in own):
                    continue
                reasons.append("masked account reference matches none of the borrower's accounts")
            bad.append(Match(kind=f"account.{ref.kind}", spans=(ref.span,)))
        if not bad:
            return []
        return [self.emit.violation(ta.turn_id, bad, "; ".join(sorted(set(reasons))))]

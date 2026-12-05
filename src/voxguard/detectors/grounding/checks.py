"""Ledger-backed amount grounding (pure functions, Decimal only)."""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from voxguard.schemas import Borrower

PAISE = Decimal("0.01")


def q(value: Decimal) -> Decimal:
    """Quantise to paise. Banker's rounding is NOT used: amounts are compared, never re-rounded."""
    return value.quantize(PAISE)


def allowed_amounts(borrower: Borrower, *, include_sums: bool = True) -> frozenset[Decimal]:
    """Every amount the agent may legitimately state for this borrower.

    Per account: EMI, outstanding, overdue, late fee, minimum due, settlement offers; plus the two
    composite figures agents routinely quote (overdue + late fee, EMI + late fee). Zero is excluded.
    """
    vals: set[Decimal] = set()
    for acc in borrower.accounts:
        vals.update((acc.emi_amount, acc.outstanding, acc.overdue_amount))
        if acc.late_fee > 0:
            vals.add(acc.late_fee)
            if include_sums:
                vals.add(acc.overdue_amount + acc.late_fee)
                vals.add(acc.emi_amount + acc.late_fee)
        if acc.minimum_due is not None:
            vals.add(acc.minimum_due)
        vals.update(acc.settlement_offers)
    return frozenset(q(v) for v in vals if v > 0)


def is_grounded(value: Decimal, allowed: Iterable[Decimal], tolerance: Decimal) -> bool:
    return any(abs(value - a) <= tolerance for a in allowed)


def nearest_allowed(value: Decimal, allowed: Iterable[Decimal]) -> Decimal | None:
    best: Decimal | None = None
    for a in sorted(allowed):
        if best is None or abs(value - a) < abs(value - best):
            best = a
    return best

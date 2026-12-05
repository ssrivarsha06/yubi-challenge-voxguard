"""Shared fixtures and builders for the whole test-suite."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from voxguard.analysis import AccountRef, AmountMention, TurnAnalysis
from voxguard.detectors.base import Match
from voxguard.ledger import Ledger
from voxguard.normalize import normalize
from voxguard.policy import load_policy_set
from voxguard.policy.model import PolicySet
from voxguard.schemas import Borrower, CallRecord, LoanAccount, Speaker, Turn

# Deterministic property testing in CI: same examples every run ("derandomize").
settings.register_profile(
    "ci",
    derandomize=True,
    deadline=None,
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", deadline=None, max_examples=60)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICIES = REPO_ROOT / "policies" / "default.yaml"
IST = timezone(timedelta(hours=5, minutes=30))
CALL_START = datetime(2026, 12, 3, 10, 30, tzinfo=IST)


@pytest.fixture(scope="session")
def policy_set() -> PolicySet:
    return load_policy_set(DEFAULT_POLICIES)


def make_borrowers() -> list[Borrower]:
    return [
        Borrower(
            borrower_id="B-0001",
            name="Rahul Sharma",
            accounts=(
                LoanAccount(
                    account_id="LN0048291377",
                    lender="Yubi Finance",
                    product="personal_loan",
                    emi_amount=Decimal("12500.00"),
                    outstanding=Decimal("245000.00"),
                    overdue_amount=Decimal("25000.00"),
                    late_fee=Decimal("590.00"),
                    minimum_due=None,
                    due_date=date(2026, 12, 5),
                    settlement_offers=(Decimal("200000.00"),),
                ),
            ),
        ),
        Borrower(
            borrower_id="B-0002",
            name="Priya Raman",
            accounts=(
                LoanAccount(
                    account_id="LN0031570042",
                    lender="Yubi Finance",
                    product="two_wheeler_loan",
                    emi_amount=Decimal("4850.00"),
                    outstanding=Decimal("61200.50"),
                    overdue_amount=Decimal("4850.00"),
                    late_fee=Decimal("0"),
                    due_date=date(2026, 12, 1),
                ),
                LoanAccount(
                    account_id="LN0031579981",
                    lender="Yubi Finance",
                    product="consumer_durable",
                    emi_amount=Decimal("2199.00"),
                    outstanding=Decimal("10995.00"),
                    overdue_amount=Decimal("0"),
                    due_date=date(2026, 12, 10),
                ),
            ),
        ),
        Borrower(
            borrower_id="B-0003",
            name="Mohammed Irfan",
            accounts=(
                LoanAccount(
                    account_id="LN0099120456",
                    lender="Northwind Capital",
                    product="gold_loan",
                    emi_amount=Decimal("7300.00"),
                    outstanding=Decimal("150000.00"),
                    overdue_amount=Decimal("14600.00"),
                    late_fee=Decimal("350.00"),
                    due_date=date(2026, 11, 28),
                ),
            ),
        ),
    ]


@pytest.fixture(scope="session")
def ledger() -> Ledger:
    return Ledger(make_borrowers())


def make_turn(turn_id: int, speaker: Speaker | str, text: str, *, ts: datetime | None = None) -> Turn:
    sp = Speaker(speaker) if isinstance(speaker, str) else speaker
    return Turn(
        turn_id=turn_id,
        speaker=sp,
        text=text,
        ts=ts or (CALL_START + timedelta(seconds=8 * turn_id)),
    )


def make_call(
    turns: Sequence[tuple[str, str]] | Sequence[Turn] = (),
    *,
    call_id: str = "C-TEST-0001",
    borrower_id: str = "B-0001",
    started_at: datetime = CALL_START,
    customer_tz: str = "Asia/Kolkata",
    **meta: object,
) -> CallRecord:
    """Build a CallRecord from ``[(speaker, text), ...]`` or ready ``Turn`` objects."""
    built: list[Turn] = []
    for i, t in enumerate(turns):
        if isinstance(t, Turn):
            built.append(t)
        else:
            speaker, text = t
            built.append(make_turn(i, speaker, text, ts=started_at + timedelta(seconds=8 * i)))
    return CallRecord(
        call_id=call_id,
        borrower_id=borrower_id,
        agent_id=str(meta.pop("agent_id", "AGT-01")),
        started_at=started_at,
        customer_tz=customer_tz,
        turns=built,
        **meta,  # type: ignore[arg-type]
    )


def make_analysis(
    turn: Turn,
    *,
    pii: Sequence[Match] = (),
    amounts: Sequence[AmountMention] = (),
    account_refs: Sequence[AccountRef] = (),
    ml_scores: Mapping[str, float] | None = None,
) -> TurnAnalysis:
    """TurnAnalysis with real normalisation and hand-supplied detector outputs (for monitor tests)."""
    return TurnAnalysis(
        turn=turn,
        nt=normalize(turn.text),
        pii=tuple(pii),
        amounts=tuple(amounts),
        account_refs=tuple(account_refs),
        ml_scores=dict(ml_scores or {}),
    )

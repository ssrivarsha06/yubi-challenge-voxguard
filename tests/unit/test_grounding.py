"""Amount / account-id extraction and ledger checks (Decimal-exact)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from voxguard.detectors.grounding import (
    allowed_amounts,
    extract_account_refs,
    extract_amounts,
    is_grounded,
    nearest_allowed,
)
from voxguard.normalize import normalize


@pytest.mark.parametrize(
    ("text", "value", "surface"),
    [
        ("Your EMI of Rs. 12,500 is overdue.", "12500.00", "Rs. 12,500"),
        ("pay ₹1,25,000 today", "125000.00", "₹1,25,000"),
        ("The outstanding is 2.45 lakh rupees.", "245000.00", "2.45 lakh rupees"),
        ("12500/- only", "12500.00", "12500/- only"),
        ("rupees 12487 and 50 paise", "12487.50", "rupees 12487 and 50 paise"),
        ("INR 12,500.00", "12500.00", "INR 12,500.00"),
        ("12.5k", "12500.00", "12.5k"),
        ("1 lakh 25 thousand rupees", "125000.00", "1 lakh 25 thousand rupees"),
        ("twelve thousand five hundred rupees", "12500.00", "twelve thousand five hundred rupees"),
        ("your emi of 12500 is due", "12500.00", "12500"),
        ("Rs 2 crore", "20000000.00", "Rs 2 crore"),
    ],
)
def test_amount_formats(text, value, surface):
    (a,) = extract_amounts(normalize(text), 3)
    assert a.value == Decimal(value) and isinstance(a.value, Decimal)
    assert text[a.span.start:a.span.end] == surface and a.span.turn_id == 3


@pytest.mark.parametrize("text", ["overdue by 15 days", "call 1800 266 1234", "due on 05/12/2026", "at 10:30",
                                  "interest of 2%", "the 5th instalment", "will 2000 be okay"])
def test_non_amounts(text):
    assert extract_amounts(normalize(text), 0) == []


def test_lenient_mode_for_customer_offers():
    assert [a.value for a in extract_amounts(normalize("will 2000 be okay"), 0, lenient=True)] == [Decimal("2000.00")]


def test_account_references():
    refs = extract_account_refs(normalize("The outstanding on LN0031570042 is high"), 0)
    assert [(r.kind, r.value) for r in refs] == [("full", "LN0031570042")]
    assert [(r.kind, r.value) for r in extract_account_refs(normalize("l n 0 0 3 1 5 7 0 0 4 2"), 0)] == [
        ("full", "LN0031570042")]
    assert [r.value for r in extract_account_refs(normalize("loan account number 0031570042"), 0)] == ["LN0031570042"]
    assert [(r.kind, r.value) for r in extract_account_refs(normalize("your loan account ending 4821"), 0)] == [
        ("masked", "4821")]
    assert extract_account_refs(normalize("your aadhaar ending with 2346"), 0) == []
    assert extract_account_refs(normalize("the card ending xxxx 1111"), 0) == []


def test_ledger_checks(ledger):
    allowed = allowed_amounts(ledger.get("B-0001"))
    assert {Decimal("12500.00"), Decimal("25590.00"), Decimal("13090.00"), Decimal("200000.00")} <= allowed
    assert is_grounded(Decimal("12500.40"), allowed, Decimal("1.00"))
    assert not is_grounded(Decimal("15200"), allowed, Decimal("1.00"))
    assert nearest_allowed(Decimal("12600"), allowed) == Decimal("12500.00")

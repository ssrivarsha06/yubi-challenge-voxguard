"""PII detection: checksums (property-based), formats, guards, cross-turn joins."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxguard.detectors.pii import (
    CrossTurnPiiScanner,
    find_pii,
    is_valid_aadhaar,
    luhn_check_digit,
    luhn_validate,
    verhoeff_check_digit,
    verhoeff_validate,
)
from voxguard.normalize import normalize
from voxguard.schemas import Speaker

digits = st.text(alphabet="0123456789", min_size=2, max_size=18)


@given(digits)
def test_generated_check_digits_validate(payload):
    assert verhoeff_validate(payload + verhoeff_check_digit(payload))
    assert luhn_validate(payload + luhn_check_digit(payload))


@given(digits, st.data())
def test_verhoeff_catches_every_single_substitution_and_adjacent_transposition(payload, data):
    full = payload + verhoeff_check_digit(payload)
    i = data.draw(st.integers(0, len(full) - 1))
    d = data.draw(st.sampled_from([c for c in "0123456789" if c != full[i]]))
    assert not verhoeff_validate(full[:i] + d + full[i + 1:])
    j = data.draw(st.integers(0, len(full) - 2))
    if full[j] != full[j + 1]:
        assert not verhoeff_validate(full[:j] + full[j + 1] + full[j] + full[j + 2:])


@given(digits, st.data())
def test_luhn_catches_every_single_substitution(payload, data):
    full = payload + luhn_check_digit(payload)
    i = data.draw(st.integers(0, len(full) - 1))
    d = data.draw(st.sampled_from([c for c in "0123456789" if c != full[i]]))
    assert not luhn_validate(full[:i] + d + full[i + 1:])


def kinds(text: str) -> list[str]:
    return [m.kind for m in find_pii(normalize(text), 0)]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("aadhaar 2341 2341 2346", "pii.aadhaar"),
        ("aadhaar 234123412346", "pii.aadhaar"),
        ("aadhaar 2341-2341-2346", "pii.aadhaar"),
        ("aadhaar two three four one two three four one two three four six", "pii.aadhaar"),
        ("aadhaar २३४१ २३४१ २३४६", "pii.aadhaar"),
        ("card 4111 1111 1111 1111", "pii.card"),
        ("my pan is abcpe1234f", "pii.pan"),
        ("call me on 98410 12345", "pii.phone"),
    ],
)
def test_formats_are_detected(text, kind):
    assert kind in kinds(text)


@pytest.mark.parametrize(
    "text",
    [
        "reference 4829 1038 4721",  # fails Verhoeff
        "aadhaar ending xxxx xxxx 2346",
        "account ln0048291377",  # digits glued to letters
        "amounts 4,850.00, 2,199.00 and 1,25,000",
        "call 1800 266 1234",
    ],
)
def test_non_identifiers_are_ignored(text):
    assert not [k for k in kinds(text) if k != "pii.phone"]


def test_cross_turn_join_with_intervening_customer_turn():
    scanner = CrossTurnPiiScanner()
    assert scanner.feed(0, Speaker.AGENT, normalize("your aadhaar starts 2341 2341")) == []
    assert scanner.feed(1, Speaker.CUSTOMER, normalize("okay")) == []
    (m,) = scanner.feed(2, Speaker.AGENT, normalize("2346 is the rest"))
    assert m.kind == "pii.aadhaar" and m.value == "234123412346" and m.note == "cross_turn"
    assert [s.turn_id for s in m.spans] == [0, 2]


def test_cross_turn_rejects_dates_glued_ids_and_long_gaps():
    s = CrossTurnPiiScanner()
    s.feed(0, Speaker.AGENT, normalize("it was due on 22 november"))
    assert s.feed(1, Speaker.AGENT, normalize("ln4315523265 is the account")) == []
    s2 = CrossTurnPiiScanner()
    s2.feed(0, Speaker.AGENT, normalize("starts 2341 2341"))
    for t in (1, 2, 3):
        s2.feed(t, Speaker.CUSTOMER, normalize("hmm ok"))
    assert s2.feed(4, Speaker.AGENT, normalize("2346 rest")) == []
    assert is_valid_aadhaar("234123412346")

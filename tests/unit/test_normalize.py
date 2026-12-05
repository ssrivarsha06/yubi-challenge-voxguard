"""Normalisation: offset maps, spoken numbers (EN/HI/TA), spelled-out tokens, homoglyphs, fillers."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxguard.normalize import NormalizedText, apply_rewrites, normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("nine eight four one", "9841"),
        ("double five", "55"),
        ("triple zero nine", "0009"),
        ("twelve thousand five hundred rupees", "12500 rupees"),
        ("one lakh twenty five thousand", "125000"),
        ("two point five lakh", "250000"),
        ("one hundred and fifty", "150"),
        ("fifteen hundred", "1500"),
        ("twenty twenty five", "20 25"),
        ("a lakh rupees", "100000 rupees"),
        ("paanch hazaar", "5000"),
        ("ek do teen char", "1234"),
        ("rendu lakh", "200000"),
        ("rs five", "rs 5"),
        ("2345 six seven", "2345 67"),
        ("the six digit code", "the 6 digit code"),
        ("2.45 lakh rupees", "2.45 lakh rupees"),  # numeral + unit word is the amount parser's job
        ("pls read out the o t p", "pls read out the otp"),
        ("c.v.v please", "cvv please"),
        ("98o1 2345", "9801 2345"),
        ("yeh call record ho umm rahi hai", "yeh call record ho rahi hai"),
    ],
)
def test_conversions(raw, expected):
    assert normalize(raw).text == expected


@pytest.mark.parametrize("raw", ["no one is here", "one moment please", "do you want to pay", "ek do din mein",
                                 "the one I told you", "oh okay", "hummus and an umbrella"])
def test_conservative_on_ordinary_language(raw):
    assert normalize(raw).text == raw.lower()


def test_unicode_folding_and_offsets():
    raw = "Kindly share the О​ТР ’now’ २३"
    nt = normalize(raw)
    assert nt.text == "kindly share the otp 'now' 23"
    s = nt.text.index("otp")
    o0, o1 = nt.to_original_span(s, s + 3)
    assert raw[o0:o1] == "О​ТР"


def test_spoken_number_span_maps_to_the_words():
    raw = "Your EMI is twelve thousand five hundred rupees."
    nt = normalize(raw)
    s = nt.text.index("12500")
    o0, o1 = nt.to_original_span(s, s + 5)
    assert raw[o0:o1] == "twelve thousand five hundred"


def test_apply_rewrites_rejects_overlaps():
    nt = NormalizedText.identity("abcdef")
    with pytest.raises(ValueError):
        apply_rewrites(nt, [(0, 3, "x"), (2, 4, "y")])
    with pytest.raises(ValueError):
        apply_rewrites(nt, [(4, 9, "x")])


@given(st.text(max_size=300))
def test_offset_map_invariants_hold_for_any_text(raw):
    nt = normalize(raw)
    assert len(nt.starts) == len(nt.ends) == len(nt.text)
    for i in range(len(nt.text)):
        assert 0 <= nt.starts[i] < nt.ends[i] <= len(raw)
        if i:
            assert nt.starts[i] >= nt.starts[i - 1] and nt.ends[i] >= nt.ends[i - 1]
    assert "  " not in nt.text


@given(st.lists(st.sampled_from(["one", "two", "lakh", "hundred", "and", "point", "five", "do", "x", "9", "rs"]),
                max_size=12))
def test_number_words_never_crash(words):
    normalize(" ".join(words))

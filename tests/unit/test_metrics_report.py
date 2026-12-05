"""Tests for the report-shaping rules shared by every metrics function (``voxguard.metrics._report``)."""

from __future__ import annotations

import math

import pytest

from voxguard.canonical import canonical_json
from voxguard.metrics._report import ROUND_DIGITS, ratio, report_ready


def test_keys_are_sorted_at_every_level_and_tuples_become_lists() -> None:
    out = report_ready({"b": {"z": 1, "a": (1, 2)}, "a": [{"y": 0, "x": None}]})
    assert list(out) == ["a", "b"]
    assert list(out["b"]) == ["a", "z"]
    assert out["b"]["a"] == [1, 2]
    assert list(out["a"][0]) == ["x", "y"]


def test_floats_are_rounded_and_negative_zero_is_folded() -> None:
    out = report_ready({"third": 1 / 3, "neg_zero": -0.0, "tiny_negative": -1e-12, "int": 3, "flag": True})
    assert out["third"] == round(1 / 3, ROUND_DIGITS) == 0.333333
    assert math.copysign(1.0, out["neg_zero"]) == 1.0
    assert math.copysign(1.0, out["tiny_negative"]) == 1.0
    assert out["int"] == 3 and isinstance(out["int"], int)
    assert out["flag"] is True
    assert canonical_json(out) == '{"flag":true,"int":3,"neg_zero":0.0,"third":0.333333,"tiny_negative":0.0}'


def test_rounding_is_idempotent() -> None:
    once = report_ready({"x": 2 / 7, "y": [0.1 + 0.2]})
    assert report_ready(once) == once


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        report_ready({"metric": bad})


def test_non_str_keys_and_non_json_types_are_rejected() -> None:
    with pytest.raises(TypeError, match="keys must be str"):
        report_ready({1: "x"})
    with pytest.raises(TypeError, match="not JSON-ready"):
        report_ready({"x": {1, 2}})


def test_ratio_is_zero_when_undefined() -> None:
    assert ratio(3, 4) == 0.75
    assert ratio(0, 0) == 0.0
    assert ratio(5, 0) == 0.0

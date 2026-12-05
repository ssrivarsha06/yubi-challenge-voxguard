"""Tests for ``voxguard.metrics.stats``: Wilson intervals, numpy-exact percentiles, latency summaries."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import binomtest

from voxguard.metrics import Z_95, latency_summary, percentile, wilson_interval

# Newcombe (1998), "Two-sided confidence intervals for the single proportion: comparison of seven
# methods", Statistics in Medicine 17:857-872, Table I, method 3 (Wilson score), 4 decimals.
NEWCOMBE_1998 = [
    (81, 263, 0.2553, 0.3662),
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0, 0.1611),
    (1, 29, 0.0061, 0.1718),
    (29, 29, 0.8830, 1.0),
]

FINITE = st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False)


# ---- wilson_interval ---------------------------------------------------------------------------
@pytest.mark.parametrize(("k", "n", "lo", "hi"), NEWCOMBE_1998)
def test_wilson_matches_published_values(k: int, n: int, lo: float, hi: float) -> None:
    got_lo, got_hi = wilson_interval(k, n)
    assert (round(got_lo, 4), round(got_hi, 4)) == (lo, hi)


@given(n=st.integers(min_value=1, max_value=500), data=st.data())
def test_wilson_matches_scipy(n: int, data: st.DataObject) -> None:
    k = data.draw(st.integers(min_value=0, max_value=n))
    reference = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    lo, hi = wilson_interval(k, n)
    assert lo == pytest.approx(float(reference.low), rel=1e-12, abs=1e-15)
    assert hi == pytest.approx(float(reference.high), rel=1e-12, abs=1e-15)


@given(n=st.integers(min_value=0, max_value=100_000), data=st.data())
def test_wilson_bounds_contain_the_estimate_and_mirror_the_complement(n: int, data: st.DataObject) -> None:
    k = data.draw(st.integers(min_value=0, max_value=n))
    lo, hi = wilson_interval(k, n)
    assert 0.0 <= lo <= hi <= 1.0
    if n:
        assert lo <= k / n <= hi
        mirror_lo, mirror_hi = wilson_interval(n - k, n)
        assert mirror_lo == pytest.approx(1.0 - hi, abs=1e-12)
        assert mirror_hi == pytest.approx(1.0 - lo, abs=1e-12)


def test_wilson_edge_cases_are_exact() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(0, 7)[0] == 0.0
    assert wilson_interval(7, 7)[1] == 1.0
    assert Z_95 == 1.959963984540054


def test_wilson_width_grows_with_z_and_shrinks_with_n() -> None:
    narrow, wide = wilson_interval(5, 10, z=1.0), wilson_interval(5, 10, z=3.0)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]
    small, large = wilson_interval(5, 10), wilson_interval(500, 1000)
    assert large[1] - large[0] < small[1] - small[0]


@pytest.mark.parametrize(
    ("successes", "n", "z", "error"),
    [
        (3, 2, Z_95, ValueError),
        (-1, 5, Z_95, ValueError),
        (0, -1, Z_95, ValueError),
        (1, 2, 0.0, ValueError),
        (1, 2, math.nan, ValueError),
        (1.0, 2, Z_95, TypeError),
        (1, 2.5, Z_95, TypeError),
    ],
)
def test_wilson_rejects_invalid_input(successes: object, n: object, z: float, error: type[Exception]) -> None:
    with pytest.raises(error):
        wilson_interval(successes, n, z)  # type: ignore[arg-type]


def test_wilson_accepts_numpy_integers() -> None:
    assert wilson_interval(np.int64(3), np.int64(10)) == wilson_interval(3, 10)


# ---- percentile ----------------------------------------------------------------------------------
@given(values=st.lists(FINITE, min_size=1, max_size=60), q=st.floats(min_value=0.0, max_value=100.0))
def test_percentile_is_bit_identical_to_numpy(values: list[float], q: float) -> None:
    assert percentile(values, q) == float(np.percentile(np.asarray(values, dtype=np.float64), q))


@given(values=st.lists(FINITE, min_size=1, max_size=40), q=st.floats(0.0, 100.0), data=st.data())
def test_percentile_ignores_input_order(values: list[float], q: float, data: st.DataObject) -> None:
    shuffled = data.draw(st.permutations(values))
    assert percentile(shuffled, q) == percentile(values, q)


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([1, 2, 3, 4], 50, 2.5),
        ([1, 2, 3, 4], 0, 1.0),
        ([1, 2, 3, 4], 100, 4.0),
        ([10.0, 1.0, 7.5, 3.0, 2.0], 12.5, 1.5),
        ([42.0], 99, 42.0),
        ((x for x in [5.0, 1.0]), 25, 2.0),  # any iterable, consumed once
    ],
)
def test_percentile_known_values(values: object, q: float, expected: float) -> None:
    assert percentile(values, q) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("values", "q", "match"),
    [
        ([], 50, "empty"),
        ([1.0, math.nan], 50, "finite"),
        ([1.0, math.inf], 50, "finite"),
        ([1.0, 2.0], -0.5, r"\[0, 100\]"),
        ([1.0, 2.0], 100.5, r"\[0, 100\]"),
        ([1.0, 2.0], math.nan, r"\[0, 100\]"),
    ],
)
def test_percentile_rejects_invalid_input(values: list[float], q: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        percentile(values, q)


# ---- latency_summary -----------------------------------------------------------------------------
def test_latency_summary_known_values() -> None:
    summary = latency_summary([0.010, 0.001, 0.0035, 0.002])
    assert summary == {
        "count": 4,
        "max_ms": 10.0,
        "mean_ms": 4.125,
        "p50_ms": 2.75,
        "p95_ms": 9.025,
        "p99_ms": 9.805,
    }
    assert list(summary) == sorted(summary)


def test_latency_summary_empty_reports_nothing_measured() -> None:
    assert latency_summary([]) == {
        "count": 0,
        "max_ms": None,
        "mean_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
    }


def test_latency_summary_rounds_to_six_decimals() -> None:
    assert latency_summary([1 / 3])["mean_ms"] == 333.333333


@pytest.mark.parametrize("bad", [-0.001, math.nan, math.inf])
def test_latency_summary_rejects_impossible_durations(bad: float) -> None:
    with pytest.raises(ValueError):
        latency_summary([0.001, bad])


@given(st.lists(st.floats(min_value=0.0, max_value=60.0), min_size=1, max_size=200))
def test_latency_summary_is_ordered_and_matches_numpy(seconds: list[float]) -> None:
    summary = latency_summary(seconds)
    ms = np.asarray(seconds, dtype=np.float64) * 1000.0
    assert summary["count"] == len(seconds)
    for q in (50, 95, 99):
        assert summary[f"p{q}_ms"] == pytest.approx(float(np.percentile(ms, q)), abs=1e-6)
    assert summary["mean_ms"] == pytest.approx(float(ms.mean()), abs=1e-6)
    stats = [summary["p50_ms"], summary["p95_ms"], summary["p99_ms"], summary["max_ms"]]
    assert stats == sorted(stats)

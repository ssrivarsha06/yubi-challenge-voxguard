"""Calibration diagnostics for the ML layer's probabilities.

The router trusts calibrated probabilities literally: ``p >= hi`` becomes a violation, ``lo <= p < hi``
is escalated (LLM judge or human review) and ``p < lo`` is cleared. These metrics measure whether that
trust is earned (reliability, ECE/MCE, Brier) and what the band costs and buys (``band_report``).

Bins are equal-width and half-open ``[lo, hi)`` except the last, which is closed so ``p == 1.0`` counts.
Sums use ``math.fsum``, so every metric is exactly invariant to the order of the examples.
"""

from __future__ import annotations

import math
import operator
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from voxguard.metrics._report import ratio, report_ready
from voxguard.metrics.stats import wilson_interval


@dataclass(frozen=True, slots=True)
class _Bin:
    lo: float
    hi: float
    count: int
    positives: int
    prob_sum: float  # math.fsum of the bin's predictions


def reliability_bins(
    probs: Iterable[float], labels: Iterable[int], n_bins: int = 10
) -> list[dict[str, float | int | None]]:
    """Reliability-diagram data: per equal-width bin ``lo``, ``hi``, ``count``, ``mean_pred``, ``frac_pos``.

    Empty bins report ``None`` for ``mean_pred``/``frac_pos`` (plotting them at 0 would be wrong).

    Raises:
        ValueError: mismatched lengths, a probability outside [0, 1], a label outside {0, 1}, or
            ``n_bins < 1``.
    """
    bins = _bins(*_validated(probs, labels), n_bins)
    return report_ready(
        [
            {
                "lo": b.lo,
                "hi": b.hi,
                "count": b.count,
                "mean_pred": b.prob_sum / b.count if b.count else None,
                "frac_pos": b.positives / b.count if b.count else None,
            }
            for b in bins
        ]
    )


def expected_calibration_error(probs: Iterable[float], labels: Iterable[int], n_bins: int = 10) -> float:
    """Count-weighted mean of ``|frac_pos - mean_pred|`` over the bins (0 = perfectly calibrated).

    Raises:
        ValueError: empty input (0.0 would claim perfect calibration), or invalid input.
    """
    probs_list, labels_list = _validated(probs, labels, require_nonempty=True)
    bins = _bins(probs_list, labels_list, n_bins)
    # (count/N) * |positives/count - prob_sum/count| == |positives - prob_sum| / N: no per-bin division.
    return math.fsum(abs(b.positives - b.prob_sum) for b in bins) / len(probs_list)


def maximum_calibration_error(probs: Iterable[float], labels: Iterable[int], n_bins: int = 10) -> float:
    """Worst ``|frac_pos - mean_pred|`` over the non-empty bins.

    Raises:
        ValueError: empty or invalid input.
    """
    bins = _bins(*_validated(probs, labels, require_nonempty=True), n_bins)
    return max(abs(b.positives - b.prob_sum) / b.count for b in bins if b.count)


def brier_score(probs: Iterable[float], labels: Iterable[int]) -> float:
    """Mean squared error ``mean((p - y)^2)`` of the probabilities (0 = perfect, 0.25 = always 0.5).

    Raises:
        ValueError: empty or invalid input.
    """
    probs_list, labels_list = _validated(probs, labels, require_nonempty=True)
    return math.fsum((p - y) ** 2 for p, y in zip(probs_list, labels_list, strict=True)) / len(probs_list)


def band_report(probs: Iterable[float], labels: Iterable[int], lo: float, hi: float) -> dict[str, Any]:
    """What the review band ``[lo, hi)`` does to a labelled sample, using the router's exact semantics.

    * ``above_hi`` (``p >= hi``, auto-violation): ``count``, ``share`` of all examples, ``precision``
      (+ Wilson ``precision_ci``), ``recall`` (share of all positives caught without review).
    * ``in_band`` (``lo <= p < hi``, escalated): ``count``, ``share`` (the review rate),
      ``positive_rate`` inside the band, ``share_of_positives`` routed to review.
    * ``below_lo`` (``p < lo``, auto-cleared): ``count``, ``share``, ``npv`` (+ Wilson ``npv_ci``),
      ``miss_rate`` (share of all positives cleared silently).

    ``recall + share_of_positives + miss_rate == 1`` whenever there is a positive. Undefined rates are
    0.0 with a ``(0, 1)`` interval.

    Raises:
        ValueError: invalid input or not ``0 <= lo <= hi <= 1``.
    """
    probs_list, labels_list = _validated(probs, labels)
    lo_f, hi_f = float(lo), float(hi)
    if not 0.0 <= lo_f <= hi_f <= 1.0:
        raise ValueError(f"band must satisfy 0 <= lo <= hi <= 1, got lo={lo!r}, hi={hi!r}")
    pairs = list(zip(probs_list, labels_list, strict=True))
    above = [y for p, y in pairs if p >= hi_f]
    band = [y for p, y in pairs if lo_f <= p < hi_f]
    below = [y for p, y in pairs if p < lo_f]
    n, positives = len(pairs), sum(labels_list)
    caught, escalated, missed = sum(above), sum(band), sum(below)
    cleared_negatives = len(below) - missed
    return report_ready(
        {
            "lo": lo_f,
            "hi": hi_f,
            "n": n,
            "positives": positives,
            "above_hi": {
                "count": len(above),
                "share": ratio(len(above), n),
                "precision": ratio(caught, len(above)),
                "precision_ci": wilson_interval(caught, len(above)),
                "recall": ratio(caught, positives),
            },
            "in_band": {
                "count": len(band),
                "share": ratio(len(band), n),
                "positive_rate": ratio(escalated, len(band)),
                "share_of_positives": ratio(escalated, positives),
            },
            "below_lo": {
                "count": len(below),
                "share": ratio(len(below), n),
                "npv": ratio(cleared_negatives, len(below)),
                "npv_ci": wilson_interval(cleared_negatives, len(below)),
                "miss_rate": ratio(missed, positives),
            },
        }
    )


def _validated(
    probs: Iterable[float], labels: Iterable[int], *, require_nonempty: bool = False
) -> tuple[list[float], list[int]]:
    """Materialise and check ``(probs, labels)``: equal length, ``p`` in [0, 1], ``y`` in {0, 1}.

    Raises:
        ValueError: on any violation (NaN probabilities included), or an empty input when required.
    """
    probs_list = [float(p) for p in probs]
    raw_labels = list(labels)
    if len(probs_list) != len(raw_labels):
        raise ValueError(f"got {len(probs_list)} probabilities but {len(raw_labels)} labels")
    if require_nonempty and not probs_list:
        raise ValueError("metric is undefined for an empty sample")
    for p in probs_list:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probabilities must lie in [0, 1], got {p!r}")
    labels_list: list[int] = []
    for y in raw_labels:
        if y not in (0, 1):
            raise ValueError(f"labels must be 0 or 1, got {y!r}")
        labels_list.append(int(y))
    return probs_list, labels_list


def _bins(probs: list[float], labels: list[int], n_bins: int) -> list[_Bin]:
    count = operator.index(n_bins)
    if count < 1:
        raise ValueError(f"n_bins must be >= 1, got {count}")
    # Edges are i / n_bins (correctly rounded), so a probability written as e.g. 0.3 lands in the bin
    # whose reported lower edge is 0.3 - membership always agrees with the reported [lo, hi).
    edges = [i / count for i in range(count + 1)]
    members: list[list[float]] = [[] for _ in range(count)]
    positives = [0] * count
    for p, y in zip(probs, labels, strict=True):
        index = min(bisect_right(edges, p) - 1, count - 1)  # p == 1.0 joins the closed last bin
        members[index].append(p)
        positives[index] += y
    return [
        _Bin(edges[i], edges[i + 1], len(members[i]), positives[i], math.fsum(members[i]))
        for i in range(count)
    ]

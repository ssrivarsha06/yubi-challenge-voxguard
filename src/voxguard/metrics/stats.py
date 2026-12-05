"""Small-sample statistics for evaluation and benchmark reports.

Pure Python on purpose: inputs are at most a few hundred thousand values, results must be bit-for-bit
reproducible across machines, and ``math.fsum`` makes every sum independent of input order.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Sequence

from voxguard.metrics._report import report_ready

Z_95 = 1.959963984540054
"""Two-sided 95% standard-normal quantile, ``scipy.stats.norm.ppf(0.975)``."""

LATENCY_PERCENTILES = (50, 95, 99)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval ``(lo, hi)`` for the binomial proportion ``successes / n``.

    Preferred over the normal (Wald) interval because it never leaves [0, 1] and keeps close to nominal
    coverage for small ``n`` and proportions near 0 or 1 - the regime of rare policy violations.
    ``n == 0`` carries no information and yields ``(0.0, 1.0)``.

    Raises:
        TypeError: ``successes`` or ``n`` is not an integer.
        ValueError: not ``0 <= successes <= n``, or ``z`` is not a positive finite number.
    """
    k = operator.index(successes)
    total = operator.index(n)
    if not 0 <= k <= total:
        raise ValueError(f"need 0 <= successes <= n, got successes={k}, n={total}")
    if not (math.isfinite(z) and z > 0):
        raise ValueError(f"z must be a positive finite number, got {z!r}")
    if total == 0:
        return 0.0, 1.0
    p = k / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denominator
    half_width = z * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total)) / denominator
    # At k == 0 (k == n) the bound is exactly 0 (1) analytically, but centre -/+ half_width only
    # reaches it up to rounding, so pin it.
    lo = 0.0 if k == 0 else max(0.0, centre - half_width)
    hi = 1.0 if k == total else min(1.0, centre + half_width)
    return lo, hi


def percentile(values: Iterable[float], q: float) -> float:
    """The ``q``-th percentile (``0 <= q <= 100``) with numpy's default ``"linear"`` interpolation.

    Bit-for-bit equal to ``numpy.percentile(values, q)`` for finite input (Hyndman & Fan type 7).

    Raises:
        ValueError: ``values`` is empty or contains a non-finite value, or ``q`` is outside [0, 100].
    """
    ordered = sorted(_finite_floats(values, "percentile values"))
    if not ordered:
        raise ValueError("percentile of an empty sequence is undefined")
    return _percentile_of_sorted(ordered, q)


def latency_summary(seconds: Iterable[float]) -> dict[str, float | int | None]:
    """Summarise latencies given in SECONDS: ``count``, ``mean_ms``, ``p50_ms``, ``p95_ms``, ``p99_ms``,
    ``max_ms`` (milliseconds, rounded to 6 decimals, sorted keys).

    An empty input yields ``count == 0`` and ``None`` for every statistic: nothing was measured, and
    reporting 0 ms would be a lie.

    Raises:
        ValueError: a latency is negative or non-finite (a clock bug, not a measurement).
    """
    ms = sorted(_finite_floats((float(s) * 1000.0 for s in seconds), "latencies"))
    if ms and ms[0] < 0.0:
        raise ValueError(f"latencies must be >= 0, got {ms[0] / 1000.0!r} s")
    summary: dict[str, float | int | None] = {"count": len(ms), "mean_ms": None, "max_ms": None}
    summary.update({f"p{q}_ms": None for q in LATENCY_PERCENTILES})
    if ms:
        summary["mean_ms"] = math.fsum(ms) / len(ms)
        summary["max_ms"] = ms[-1]
        summary.update({f"p{q}_ms": _percentile_of_sorted(ms, q) for q in LATENCY_PERCENTILES})
    return report_ready(summary)


def _finite_floats(values: Iterable[float], what: str) -> list[float]:
    out = [float(v) for v in values]
    for v in out:
        if not math.isfinite(v):
            raise ValueError(f"{what} must be finite, got {v!r}")
    return out


def _percentile_of_sorted(ordered: Sequence[float], q: float) -> float:
    """Percentile of an already sorted, non-empty sequence; mirrors numpy's ``_quantile`` step by step."""
    qf = float(q)
    if not 0.0 <= qf <= 100.0:  # also rejects NaN
        raise ValueError(f"percentile q must be in [0, 100], got {q!r}")
    position = (len(ordered) - 1) * (qf / 100.0)
    lower = math.floor(position)
    if lower >= len(ordered) - 1:
        return ordered[-1]
    a, b = ordered[lower], ordered[lower + 1]
    t = position - lower
    # numpy interpolates from the nearer neighbour, which keeps the result exact at both ends of the
    # interval; doing the same makes the results bit-identical, not just close.
    return b - (b - a) * (1.0 - t) if t >= 0.5 else a + (b - a) * t

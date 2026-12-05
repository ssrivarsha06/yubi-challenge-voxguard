"""Report shaping shared by the metrics modules: one place for the rounding and zero-division rules."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

ROUND_DIGITS = 6


def ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator``, or ``0.0`` when the denominator is zero.

    Every rate in a VoxGuard report follows this convention (as scikit-learn's ``zero_division=0``);
    the accompanying count, and a Wilson interval of ``(0, 1)``, show that the value is undefined.
    """
    return numerator / denominator if denominator else 0.0


def report_ready(obj: Any) -> Any:
    """Deep-copy ``obj`` into deterministic, JSON-ready form.

    Mapping keys are sorted (they must be ``str``), tuples and lists become lists, floats are rounded
    to ``ROUND_DIGITS`` decimals and ``-0.0`` becomes ``0.0``, so equal inputs always serialise to
    identical bytes. Non-finite floats and non-JSON types raise: ``canonical_json`` forbids NaN, and a
    NaN metric is a bug that must not be written into a report.
    """
    if isinstance(obj, Mapping):
        keys = list(obj)
        if not all(isinstance(k, str) for k in keys):
            raise TypeError(f"report keys must be str, got {sorted(map(repr, keys))}")
        return {k: report_ready(obj[k]) for k in sorted(keys)}
    if isinstance(obj, list | tuple):
        return [report_ready(item) for item in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite value in report: {obj!r}")
        return float(round(obj, ROUND_DIGITS)) + 0.0  # "+ 0.0" folds -0.0 into 0.0
    if obj is None or isinstance(obj, str | int):  # bool is an int
        return obj
    raise TypeError(f"value of type {type(obj).__name__} is not JSON-ready")

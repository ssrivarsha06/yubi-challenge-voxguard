"""Evaluation and operational metrics: interval statistics, calibration and call-level detection quality."""

from voxguard.metrics.calibration import (
    band_report,
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_bins,
)
from voxguard.metrics.classification import (
    MISSING,
    NO_TAG,
    Confusion,
    GroupKey,
    by_adversarial_tag,
    by_scenario,
    evaluate_by_group,
    evaluate_verdicts,
)
from voxguard.metrics.stats import Z_95, latency_summary, percentile, wilson_interval

__all__ = [
    "MISSING",
    "NO_TAG",
    "Z_95",
    "Confusion",
    "GroupKey",
    "band_report",
    "brier_score",
    "by_adversarial_tag",
    "by_scenario",
    "evaluate_by_group",
    "evaluate_verdicts",
    "expected_calibration_error",
    "latency_summary",
    "maximum_calibration_error",
    "percentile",
    "reliability_bins",
    "wilson_interval",
]

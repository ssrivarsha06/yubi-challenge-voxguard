"""Plain-text run summary printed at the end of ``voxguard demo``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x:5.3f}"


def print_summary(metrics: Mapping[str, Any], bench: Mapping[str, Any], out: Path, elapsed_s: float) -> None:
    ev = metrics["evaluation"]
    lines = ["", "=" * 78, "VoxGuard end-to-end run", "=" * 78]
    splits = [s for s in ("test_in", "dev_oot", "test_oot") if s in ev]
    lines.append(f"{'policy':<8}" + "".join(f"{s + ' P/R':>19}" for s in splits) + f"{'E support':>11}")
    per = {s: ev[s]["overall"]["per_policy"] for s in splits}
    for pid in per[splits[-1]]:
        cells = []
        for s in splits:
            e = per[s][pid]
            p = _pct(e["precision"] if e["tp"] + e["fp"] else None)
            r = _pct(e["recall"] if e["tp"] + e["fn"] else None)
            cells.append(f"{p:>10} / {r:<6}")
        last = per[splits[-1]][pid]
        lines.append(f"{pid:<8}" + "".join(cells) + f"{last['tp'] + last['fn']:>9}")
    for split in splits:
        m = ev[split]["overall"]["micro"]
        lines.append(f"micro {split:<9} precision {m['precision']:.3f} [{m['precision_ci'][0]:.3f}, {m['precision_ci'][1]:.3f}]"
                     f"  recall {m['recall']:.3f} [{m['recall_ci'][0]:.3f}, {m['recall_ci'][1]:.3f}]")
    lines.append("-" * 78)
    for label, cal in sorted(metrics["calibration"]["test_oot"].items()):
        lines.append(f"calibration {label:<9} ECE {cal['calibrated']['ece']:.4f} (uncalibrated {cal['uncalibrated']['ece']:.4f})"
                     f"  Brier {cal['calibrated']['brier']:.4f}")
    b = bench["test_oot"]
    lines.append(f"throughput   {b['calls_per_s']:.0f} calls/s on 1 core = {b['headroom_vs_requirement']:.0f}x the "
                 f"100k calls/day requirement")
    lat, st = b["latency"], bench["streaming_per_turn"]
    lines.append(f"latency/call p50 {lat['p50_ms']:.2f} ms  p95 {lat['p95_ms']:.2f} ms  p99 {lat['p99_ms']:.2f} ms;"
                 f"  per turn p99 {st['p99_ms']:.2f} ms")
    esc = bench["llm_escalation"]
    lines.append(f"escalation   {esc['review_items_per_call']:.4f} uncertain-band items/call "
                 f"-> {esc['cost_model']['escalations_per_day']:.0f}/day at 100k calls")
    lines.append("-" * 78)
    for split, inv in metrics["invariants"].items():
        ok = inv["completeness_holds"] and inv["deterministic_rerun_identical"] and inv["exactly_once_holds"]
        lines.append(f"invariants {split:<9} {'PASS' if ok else 'FAIL'}: {inv['records_in']} records -> "
                     f"{inv['verdicts_out']} verdicts ({inv['unparseable']} unparseable), deterministic="
                     f"{inv['deterministic_rerun_identical']}, replay +{inv['alerts_on_replay']} alerts")
    lines.append("-" * 78)
    lines.append(f"report: {out / 'report.html'}   metrics: {out / 'metrics.json'}   total {elapsed_s:.1f}s")
    print("\n".join(lines))

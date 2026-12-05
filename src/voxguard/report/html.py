"""Render the static, self-contained HTML report from ``metrics.json`` / ``benchmark.json`` data."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from voxguard import __version__
from voxguard.policy.model import PolicySet
from voxguard.report.charts import Interval, forest_svg, hbar_svg, legend_html, reliability_svg
from voxguard.report.template import TEMPLATE
from voxguard.schemas import CallVerdict

SPLITS = (("test_in", "In-template (A-C)", "--series-1"), ("dev_oot", "Dev out-of-template (D)", "--series-3"),
          ("test_oot", "Held-out test (E)", "--series-2"))
NO_TAG_LABEL = "(no perturbation)"


def _f(x: Any, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _interval(entry: Mapping[str, Any], rate: str, denominator: int, n_key: str = "") -> Interval:
    if denominator <= 0:
        return Interval(None)
    lo, hi = entry[f"{rate}_ci"]
    return Interval(entry[rate], lo, hi, denominator)


def _policy_intervals(per_policy: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Interval], dict[str, Interval]]:
    precision, recall = {}, {}
    for pid, e in per_policy.items():
        precision[pid] = _interval(e, "precision", e["tp"] + e["fp"])
        recall[pid] = _interval(e, "recall", e["tp"] + e["fn"])
    return precision, recall


def _rate_with_ci(e: Mapping[str, Any], rate: str, denominator: int) -> str:
    if denominator <= 0:
        return "n/a"
    lo, hi = e[f"{rate}_ci"]
    return f"{e[rate]:.3f} [{lo:.2f}, {hi:.2f}]"


def sample_findings(verdicts: Iterable[CallVerdict], limit: int = 14) -> list[dict[str, Any]]:
    """First violation per (policy, source), deterministic order - for the evidence table."""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for verdict in sorted(verdicts, key=lambda v: v.call_id):
        for v in verdict.violations:
            key = (v.policy_id, v.source.value)
            if key in seen or not v.evidence:
                continue
            seen.add(key)
            out.append({"call_id": verdict.call_id, "policy": f"{v.policy_id} {v.policy_name}", "turn": v.turn_id,
                        "source": f"{v.source.value} ({v.confidence:.2f})", "excerpt": v.evidence[0].excerpt})
    out.sort(key=lambda e: (e["policy"], e["source"]))
    return out[:limit]


def build_context(
    metrics: Mapping[str, Any],
    bench: Mapping[str, Any],
    policy_set: PolicySet,
    examples: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    evaluation = metrics["evaluation"]
    oot = evaluation["test_oot"]["overall"]
    names = {p.id: p.name for p in policy_set.policies}
    rows = [(pid, f"{pid} {names.get(pid, '')}".strip()) for pid in oot["per_policy"]]

    # ---- forest plots ------------------------------------------------------------------------
    prec_series, rec_series, policy_table = [], [], []
    for split, label, var in SPLITS:
        per_policy = evaluation[split]["overall"]["per_policy"]
        prec, rec = _policy_intervals(per_policy)
        prec_series.append((label, var, prec))
        rec_series.append((label, var, rec))
        for pid, e in per_policy.items():
            policy_table.append({
                "policy": f"{pid} {names.get(pid, '')}", "split": label, "tp": e["tp"], "fp": e["fp"], "fn": e["fn"],
                "precision": _rate_with_ci(e, "precision", e["tp"] + e["fp"]),
                "recall": _rate_with_ci(e, "recall", e["tp"] + e["fn"]),
                "f1": _f(e.get("f1")) if e["tp"] + e["fp"] + e["fn"] else "n/a",
            })
    policy_table.sort(key=lambda r: (r["policy"], r["split"]))

    # ---- robustness by perturbation ------------------------------------------------------------
    robustness_items, robustness_table = [], []
    for tag, rep in evaluation["test_oot"]["by_adversarial_tag"].items():
        micro = rep["micro"]
        positives = micro["tp"] + micro["fn"]
        name = NO_TAG_LABEL if tag.startswith("(") or tag in ("none", "<none>", "untagged") else tag
        recall = micro["recall"] if positives else None
        robustness_items.append((name, recall, f"{name}: recall {_f(recall)} over {positives} labelled violations, "
                                               f"{rep['calls']['scored']} calls"))
        robustness_table.append({"tag": name, "calls": rep["calls"]["scored"],
                                 "precision": _rate_with_ci(micro, "precision", micro["tp"] + micro["fp"]),
                                 "recall": _rate_with_ci(micro, "recall", positives)})

    # ---- calibration ----------------------------------------------------------------------------
    calib_panels, calib_table = [], []
    for split, split_label, _var in SPLITS:
        for lbl, c in sorted(metrics["calibration"].get(split, {}).items()):
            band = c["band"]
            calib_table.append({
                "label": lbl, "split": split_label,
                "ece_cal": _f(c["calibrated"]["ece"]), "ece_raw": _f(c["uncalibrated"]["ece"]),
                "brier_cal": _f(c["calibrated"]["brier"]), "brier_raw": _f(c["uncalibrated"]["brier"]),
                "in_band": _f(band.get("band_share", band.get("share_in_band"))),
                "prec_hi": _f(band.get("precision_above", band.get("precision_above_hi"))),
                "npv_lo": _f(band.get("npv_below", band.get("npv_below_lo"))),
            })
            if split == "test_oot":
                calib_panels.append({
                    "label": f"{lbl} ({'agent' if lbl == 'abuse' else 'customer'} turns)",
                    "n": c["n"], "ece_cal": _f(c["calibrated"]["ece"]), "ece_raw": _f(c["uncalibrated"]["ece"]),
                    "svg": reliability_svg(
                        f"Reliability diagram for {lbl}",
                        [("Calibrated (isotonic)", "--series-1", c["calibrated"]["reliability"]),
                         ("Uncalibrated", "--series-2", c["uncalibrated"]["reliability"])],
                    ),
                })

    # ---- latency / throughput / cost --------------------------------------------------------------
    latency_table = []
    for key, name in (("test_in", "per call, in-template batch"), ("dev_oot", "per call, dev (D) batch"),
                      ("test_oot", "per call, held-out (E) batch")):
        b = bench[key]
        lat = b["latency"]
        latency_table.append({"name": name, "count": lat["count"], "p50": _f(lat["p50_ms"], 2),
                              "p95": _f(lat["p95_ms"], 2), "p99": _f(lat["p99_ms"], 2), "max": _f(lat["max_ms"], 2),
                              "throughput": f"{b['calls_per_s']:.0f} calls/s ({b['headroom_vs_requirement']:.0f}x)"})
    st = bench["streaming_per_turn"]
    latency_table.append({"name": "per turn, streaming session (kill-switch decision)", "count": st["count"],
                          "p50": _f(st["p50_ms"], 2), "p95": _f(st["p95_ms"], 2), "p99": _f(st["p99_ms"], 2),
                          "max": _f(st["max_ms"], 2), "throughput": ""})
    esc = bench["llm_escalation"]
    cm = esc["cost_model"]
    costs = ", ".join(f"{m} ${v['usd_per_day']:,.2f}" for m, v in cm.items() if isinstance(v, dict))
    ks = bench["kill_switch"]
    kill_text = (f"replaying the {ks['calls_with_terminating_violation']} out-of-template calls that carry a "
                 f"terminate-class violation turn by turn (no look-ahead), the kill switch fired in {ks['fired']} "
                 f"and on exactly the labelled turn in {ks['fired_on_labelled_turn']}."
                 ) if ks.get("calls_with_terminating_violation") else "n/a"

    # ---- invariants + KPI tiles ---------------------------------------------------------------------
    checks = []
    for split, label, _var in SPLITS:
        inv = metrics["invariants"][split]
        checks += [
            {"ok": inv["completeness_holds"], "label": f"{label}: every record yields one verdict",
             "detail": f"{inv['records_in']} in -> {inv['verdicts_out']} verdicts + {inv['duplicates_collapsed']} dup"},
            {"ok": inv["deterministic_rerun_identical"], "label": f"{label}: re-run is byte-identical",
             "detail": f"sha256 {inv['verdicts_sha256'][:12]}"},
            {"ok": inv["exactly_once_holds"], "label": f"{label}: replay inserts zero duplicate alerts",
             "detail": f"{inv['alerts_first_write']} alerts, replay +{inv['alerts_on_replay']}"},
            {"ok": inv["errors"] == 0, "label": f"{label}: no engine errors (fail-closed path unused)",
             "detail": f"{inv['errors']} errors, {inv['unparseable']} unparseable inputs"},
        ]
        sa = evaluation[split]["overall"]["status_accuracy"]
        if sa["n"]:
            checks.append({"ok": sa["correct"] == sa["n"], "label": f"{label}: corrupted inputs flagged UNPARSEABLE",
                           "detail": f"{sa['correct']}/{sa['n']}"})
    micro = oot["micro"]
    b_oot = bench["test_oot"]
    tiles = [
        {"label": "Held-out recall (family E)", "value": _f(micro["recall"]),
         "note": f"95% CI {micro['recall_ci'][0]:.3f}-{micro['recall_ci'][1]:.3f}, all policies"},
        {"label": "Held-out precision (family E)", "value": _f(micro["precision"]),
         "note": f"95% CI {micro['precision_ci'][0]:.3f}-{micro['precision_ci'][1]:.3f}"},
        {"label": "In-template recall", "value": _f(evaluation['test_in']['overall']['micro']['recall']),
         "note": "unseen seeds, seen phrasing"},
        {"label": "Throughput", "value": f"{b_oot['calls_per_s']:.0f}/s",
         "note": f"{b_oot['headroom_vs_requirement']:.0f}x the 100k/day requirement"},
        {"label": "p99 latency per call", "value": f"{b_oot['latency']['p99_ms']:.1f} ms",
         "note": f"per turn p99 {st['p99_ms']:.2f} ms"},
        {"label": "Invariants holding", "value": f"{sum(c['ok'] for c in checks)}/{len(checks)}",
         "note": "verified on this run"},
    ]
    return {
        "version": __version__,
        "policy_name": policy_set.name,
        "policy_fp": metrics["policy_fingerprint"],
        "model_fp": metrics.get("model_fingerprint") or "none",
        "tiles": tiles,
        "checks": checks,
        "forest_legend": legend_html([(label, var) for _s, label, var in SPLITS]),
        "precision_svg": forest_svg("Precision per policy", rows, prec_series),
        "recall_svg": forest_svg("Recall per policy", rows, rec_series),
        "policy_table": policy_table,
        "robustness_svg": hbar_svg("Recall by perturbation", robustness_items),
        "robustness_table": robustness_table,
        "calib_legend": legend_html([("Calibrated (isotonic)", "--series-1"), ("Uncalibrated", "--series-2")]),
        "calib_panels": calib_panels,
        "calib_table": calib_table,
        "band": esc["review_band"],
        "required": f"{bench.get('required_calls_per_s', 2.53):.2f}",
        "latency_table": latency_table,
        "escalation": {"rate": _f(esc["review_items_per_call"], 4),
                       "per_day": f"{cm['escalations_per_day']:,.0f}", "costs": costs},
        "kill_switch": kill_text,
        "examples": list(examples),
        "stages": ", ".join(f"{k} {v:.1f}s" for k, v in bench.get("stages_s", {}).items()),
        "environment": ", ".join(f"{k}={v}" for k, v in sorted(bench.get("environment", {}).items())),
    }


def render_report(
    metrics: Mapping[str, Any],
    bench: Mapping[str, Any],
    policy_set: PolicySet,
    path: str | Path,
    examples: Sequence[Mapping[str, Any]] = (),
) -> Path:
    env = Environment(autoescape=select_autoescape(default=True, default_for_string=True))
    html = env.from_string(TEMPLATE).render(**build_context(metrics, bench, policy_set, examples))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8", newline="\n")
    return p

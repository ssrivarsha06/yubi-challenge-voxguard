"""End-to-end run used by ``make run`` / ``docker run``.

generate (3 seeded splits) -> train + calibrate -> audit held-out splits from JSONL -> evaluate against
ground truth -> verify invariants live (determinism, idempotency, completeness) -> benchmark ->
cost model -> metrics.json / benchmark.json / verdicts / alerts.db / report.html.

Split design (anti-overfitting):
  train     template families A-C, seed s+1   -> fits the ML layer; the only data rules were tuned on
  test_in   template families A-C, seed s+2   -> in-template generalisation (new seeds, same phrasing)
  dev_oot   template family D,     seed s+3   -> development set: the only out-of-template data used to
                                                 broaden rule vocabulary (so it is no longer "unseen")
  test_oot  template family E,     seed s+4   -> HELD-OUT TEST: written before tuning; its errors were never inspected
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voxguard import __version__
from voxguard.canonical import canonical_json
from voxguard.datagen import OOT_FAMILIES, TRAIN_FAMILIES, GenConfig, generate, write_dataset
from voxguard.engine import AuditEngine, audit_lines, audit_partitioned, write_verdicts
from voxguard.engine.canonicalize import canonical_turns
from voxguard.engine.factory import EngineSpec
from voxguard.ingest.jsonl import read_jsonl
from voxguard.metrics import (
    band_report,
    brier_score,
    by_adversarial_tag,
    by_scenario,
    evaluate_by_group,
    evaluate_verdicts,
    expected_calibration_error,
    latency_summary,
    reliability_bins,
)
from voxguard.metrics._report import report_ready
from voxguard.ml import LABEL_SPEAKER, TurnClassifier, make_judge
from voxguard.normalize import normalize
from voxguard.policy import load_policy_set
from voxguard.policy.loader import default_policy_path
from voxguard.report import render_report, sample_findings
from voxguard.schemas import CallLabel, TurnExample, VerdictStatus
from voxguard.sink import AlertSink

logger = logging.getLogger(__name__)

CALLS_PER_DAY = 100_000
CALLING_WINDOW_HOURS = 11
EVAL_SPLITS = ("test_in", "dev_oot", "test_oot")
REQUIRED_CALLS_PER_S = CALLS_PER_DAY / (CALLING_WINDOW_HOURS * 3600)
# List prices (USD per 1M tokens) used only for the cost model; see SUBMISSION.md.
JUDGE_PRICING = {"claude-opus-5-5": (4.00, 20.00), "claude-haiku-5-5": (0.10, 0.50)}
# ESTIMATE (not measured): system prompt + policy + 4 redacted context turns ~ 600 tokens in; the JSON verdict
# plus low-effort adaptive thinking ~ 300 tokens out. Validate with messages.count_tokens before relying on it.
JUDGE_TOKENS_IN, JUDGE_TOKENS_OUT = 600, 300


@dataclass(frozen=True)
class DemoConfig:
    out: Path
    seed: int = 20261205
    train_calls: int = 1200
    test_in_calls: int = 400
    dev_oot_calls: int = 400
    test_oot_calls: int = 1000
    judge: str = "none"
    workers: int = 1
    policies: Path = field(default_factory=default_policy_path)

    @classmethod
    def quick(cls, out: Path) -> DemoConfig:
        return cls(out=out, train_calls=400, test_in_calls=150, dev_oot_calls=150, test_oot_calls=300)


class _Stopwatch:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self._t0 = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.stages[name] = round(now - self._t0, 3)
        self._t0 = now


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _calibration(clf: TurnClassifier, examples: Sequence[TurnExample], band: tuple[float, float]) -> dict:
    out: dict[str, Any] = {}
    for label in clf.labels:
        rows = [e for e in examples if e.speaker is LABEL_SPEAKER[label] and label in e.labels]
        if not rows:
            continue
        texts = [normalize(e.text).text for e in rows]
        y = [int(e.labels[label]) for e in rows]
        # rounded like engine scores: float32 BLAS differs in the last bits across platforms
        cal = [round(x, 4) for x in clf.predict_proba(label, texts)]
        raw = [round(x, 4) for x in clf.predict_proba_uncalibrated(label, texts)]
        out[label] = {
            "n": len(rows),
            "positives": sum(y),
            "calibrated": {
                "ece": expected_calibration_error(cal, y),
                "brier": brier_score(cal, y),
                "reliability": reliability_bins(cal, y),
            },
            "uncalibrated": {
                "ece": expected_calibration_error(raw, y),
                "brier": brier_score(raw, y),
                "reliability": reliability_bins(raw, y),
            },
            "band": band_report(cal, y, band[0], band[1]),
        }
    return report_ready(out)


def _kill_switch_timeliness(engine: AuditEngine, calls, labels: list[CallLabel], policy_set) -> dict:
    """Calls labelled with a terminate-class violation, replayed ONLINE turn by turn: did the kill switch
    fire at all, and did it fire on exactly the labelled turn (no look-ahead is possible)?"""
    terminating = {p.id for p in policy_set.policies if p.action.value == "terminate_call"}
    first_label = {}
    for lab in labels:
        labelled = [v.turn_id for v in lab.violations if v.policy_id in terminating and v.turn_id >= 0]
        if labelled:
            first_label[lab.call_id] = min(labelled)
    fired_any = fired_exact = 0
    for call in sorted(calls, key=lambda c: (c.started_at, c.call_id)):
        if call.call_id not in first_label:
            continue
        turns, warnings = canonical_turns(call)
        nts = {t.turn_id: normalize(t.text) for t in turns}
        scores = engine.score_turns(turns, nts)
        session = engine.open(call, warnings=warnings)
        fired_at = None
        for t in turns:
            if session.process_turn(t, nt=nts[t.turn_id], ml_scores=scores[t.turn_id]).terminate and fired_at is None:
                fired_at = t.turn_id
        session.finish()
        fired_any += fired_at is not None
        fired_exact += fired_at == first_label[call.call_id]
    total = len(first_label)
    return {"calls_with_terminating_violation": total, "fired": fired_any, "fired_on_labelled_turn": fired_exact,
            "rate_fired": round(fired_any / total, 6) if total else None,
            "rate_exact_turn": round(fired_exact / total, 6) if total else None}


def _cost_model(review_rate_per_call: float) -> dict:
    escalations = review_rate_per_call * CALLS_PER_DAY
    out = {"escalations_per_day": round(escalations, 1), "tokens_per_escalation": [JUDGE_TOKENS_IN, JUDGE_TOKENS_OUT]}
    for model, (pin, pout) in JUDGE_PRICING.items():
        per = (JUDGE_TOKENS_IN * pin + JUDGE_TOKENS_OUT * pout) / 1_000_000
        out[model] = {"usd_per_escalation": round(per, 6), "usd_per_day": round(per * escalations, 2)}
    return out


def run_demo(cfg: DemoConfig) -> dict[str, Any]:
    out = cfg.out
    out.mkdir(parents=True, exist_ok=True)
    sw = _Stopwatch()
    policy_set = load_policy_set(cfg.policies)
    policy_ids = [p.id for p in policy_set.policies]
    band = policy_set.settings.ml.review_band

    # 1. data ---------------------------------------------------------------------------------
    splits = {
        "train": GenConfig(seed=cfg.seed + 1, n_calls=cfg.train_calls, split="train",
                           families=TRAIN_FAMILIES, label_noise=0.03),
        "test_in": GenConfig(seed=cfg.seed + 2, n_calls=cfg.test_in_calls, split="test_in_template",
                             families=TRAIN_FAMILIES),
        "dev_oot": GenConfig(seed=cfg.seed + 3, n_calls=cfg.dev_oot_calls, split="dev_oot",
                             families=OOT_FAMILIES[:1], adversarial_rate=0.35),
        "test_oot": GenConfig(seed=cfg.seed + 4, n_calls=cfg.test_oot_calls, split="test_oot",
                              families=OOT_FAMILIES[1:], adversarial_rate=0.35),
    }
    datasets = {name: generate(c) for name, c in splits.items()}
    files = {name: write_dataset(ds, out / "data" / name) for name, ds in datasets.items()}
    sw.lap("generate")

    # 2. train + calibrate --------------------------------------------------------------------
    clf = TurnClassifier.train(datasets["train"].turn_examples, seed=cfg.seed, calibration="isotonic")
    model_dir = out / "model"
    clf.save(model_dir)
    sw.lap("train")
    calibration = {
        split: _calibration(clf, datasets[split].turn_examples, band) for split in EVAL_SPLITS
    }
    sw.lap("calibration")

    judge = make_judge(cfg.judge) if cfg.judge != "none" else None
    evaluation: dict[str, Any] = {}
    bench: dict[str, Any] = {"required_calls_per_s": round(REQUIRED_CALLS_PER_S, 4)}
    examples: list[dict[str, Any]] = []
    invariants: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        ds = datasets[split]
        parsed = read_jsonl(files[split]["calls"])
        t0 = time.perf_counter()
        if cfg.workers > 1:
            factory = EngineSpec(str(cfg.policies), str(files[split]["ledger"]), str(model_dir), cfg.judge)
            res = audit_partitioned(factory, parsed, cfg.workers)
        else:
            res = audit_lines(AuditEngine(policy_set, ds.ledger, scorer=clf, judge=judge), parsed)
        wall = time.perf_counter() - t0
        vpath = write_verdicts(res.verdicts, out / f"verdicts_{split}.jsonl")
        if split == "test_oot":
            examples = sample_findings(res.verdicts)
        sw.lap(f"audit_{split}")

        evaluation[split] = {
            "overall": evaluate_verdicts(res.verdicts, ds.labels, policy_ids),
            "by_adversarial_tag": evaluate_by_group(res.verdicts, ds.labels, policy_ids, by_adversarial_tag),
            "by_scenario": evaluate_by_group(res.verdicts, ds.labels, policy_ids, by_scenario),
        }
        audited = len(res.latencies_s)
        review_items = sum(len(v.review_items) for v in res.verdicts)
        bench[split] = {
            "calls_audited": audited,
            "review_items": review_items,
            "wall_s": round(wall, 3),
            "calls_per_s": round(audited / wall, 1) if wall else None,
            "headroom_vs_requirement": round((audited / wall) / REQUIRED_CALLS_PER_S, 1) if wall else None,
            "latency": latency_summary(res.latencies_s),
        }

        # live invariant checks --------------------------------------------------------------
        rerun = audit_lines(AuditEngine(policy_set, ds.ledger, scorer=clf, judge=judge), read_jsonl(files[split]["calls"]))
        rerun_path = write_verdicts(rerun.verdicts, out / f".rerun_{split}.jsonl")
        deterministic = _sha256(vpath) == _sha256(rerun_path)
        rerun_path.unlink()
        db = out / f"alerts_{split}.db"
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(f"{db}{suffix}").unlink(missing_ok=True)  # fresh store per run
        with AlertSink(db) as sink:
            first = sum(sink.write_verdict(v) for v in res.verdicts)
            replay = sum(sink.write_verdict(v) for v in res.verdicts)
            stored = sink.count_alerts()
        invariants[split] = {
            "records_in": res.n_records,
            "verdicts_out": len(res.verdicts),
            "duplicates_collapsed": res.n_duplicates,
            "completeness_holds": len(res.verdicts) + res.n_duplicates == res.n_records,
            "unparseable": res.count(VerdictStatus.UNPARSEABLE),
            "errors": res.count(VerdictStatus.ERROR),
            "verdicts_sha256": _sha256(vpath),
            "deterministic_rerun_identical": deterministic,
            "alerts_first_write": first,
            "alerts_on_replay": replay,
            "alerts_stored": stored,
            "exactly_once_holds": replay == 0 and stored == first,
        }
        sw.lap(f"invariants_{split}")

    # streaming / kill switch on the out-of-template split ----------------------------------------
    ds = datasets["test_oot"]

    engine = AuditEngine(policy_set, ds.ledger, scorer=clf, judge=judge)
    per_turn: list[float] = []
    for call in sorted(ds.calls, key=lambda c: (c.started_at, c.call_id))[:120]:
        turns, warnings = canonical_turns(call)
        session = engine.open(call, warnings=warnings)
        for t in turns:
            t0 = time.perf_counter()
            session.process_turn(t)
            per_turn.append(time.perf_counter() - t0)
        session.finish()
    bench["streaming_per_turn"] = latency_summary(per_turn)
    bench["kill_switch"] = _kill_switch_timeliness(AuditEngine(policy_set, ds.ledger, scorer=clf), ds.calls,
                                                  ds.labels, policy_set)
    sw.lap("streaming")

    audited_oot = bench["test_oot"]["calls_audited"]
    review_rate = bench["test_oot"]["review_items"] / audited_oot if audited_oot else 0.0
    bench["llm_escalation"] = {
        "review_band": list(band),
        "review_items_per_call": round(review_rate, 6),
        "cost_model": _cost_model(review_rate),
    }
    bench["stages_s"] = sw.stages
    bench["environment"] = _environment(cfg)

    metrics = {
        "voxguard_version": __version__,
        "policy_fingerprint": policy_set.fingerprint(),
        "model_fingerprint": clf.fingerprint(),
        "config": {"seed": cfg.seed, "splits": {k: {"n_calls": v.n_calls, "families": list(v.families),
                                                     "seed": v.seed} for k, v in splits.items()}},
        "evaluation": evaluation,
        "calibration": calibration,
        "invariants": invariants,
    }
    (out / "metrics.json").write_text(canonical_json(metrics) + "\n", encoding="utf-8", newline="\n")
    (out / "benchmark.json").write_text(canonical_json(bench) + "\n", encoding="utf-8", newline="\n")
    render_report(metrics, bench, policy_set, out / "report.html", examples)
    sw.lap("report")
    return {"metrics": metrics, "benchmark": bench}


def _environment(cfg: DemoConfig) -> dict:
    import os
    import platform

    import numpy
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
        "workers": cfg.workers,
        "judge": cfg.judge,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }

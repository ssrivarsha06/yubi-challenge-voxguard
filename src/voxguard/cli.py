"""Command-line interface: ``voxguard <command>`` (also ``python -m voxguard``)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

from voxguard import __version__

logger = logging.getLogger("voxguard")


def _configure_io(verbose: bool) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


# ---- commands ---------------------------------------------------------------------------------
def cmd_demo(args: argparse.Namespace) -> int:
    from voxguard.demo import DemoConfig, run_demo
    from voxguard.report.console import print_summary

    out = Path(args.out)
    cfg = DemoConfig.quick(out) if args.quick else DemoConfig(out=out)
    cfg = DemoConfig(**{**cfg.__dict__, "judge": args.judge, "workers": args.workers,
                        **({"seed": args.seed} if args.seed is not None else {}),
                        **({"policies": Path(args.policies)} if args.policies else {})})
    t0 = time.perf_counter()
    result = run_demo(cfg)
    print_summary(result["metrics"], result["benchmark"], out, time.perf_counter() - t0)
    return 0 if all(inv["completeness_holds"] and inv["deterministic_rerun_identical"] and inv["exactly_once_holds"]
                    for inv in result["metrics"]["invariants"].values()) else 2


def cmd_generate(args: argparse.Namespace) -> int:
    from voxguard.datagen import OOT_FAMILIES, TRAIN_FAMILIES, GenConfig, generate, write_dataset

    families = {"train": TRAIN_FAMILIES, "oot": OOT_FAMILIES}.get(args.families) or tuple(args.families.split(","))
    cfg = GenConfig(seed=args.seed, n_calls=args.n_calls, split=args.split, families=families,
                    corrupt_rate=args.corrupt_rate, adversarial_rate=args.adversarial_rate,
                    label_noise=args.label_noise)
    paths = write_dataset(generate(cfg), Path(args.out))
    for name, p in sorted(paths.items()):
        print(f"{name:>8}: {p}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from voxguard.ml import TurnClassifier
    from voxguard.schemas import TurnExample

    examples = [TurnExample.model_validate_json(line)
                for line in Path(args.turns).read_text(encoding="utf-8").splitlines() if line.strip()]
    clf = TurnClassifier.train(examples, seed=args.seed, calibration=args.calibration)
    path = clf.save(Path(args.out))
    print(f"model saved to {path} (fingerprint {clf.fingerprint()[:16]})")
    return 0


def _engine_spec(args: argparse.Namespace):
    from voxguard.engine.factory import EngineSpec
    from voxguard.policy.loader import default_policy_path

    return EngineSpec(
        policies=str(args.policies or default_policy_path()),
        ledger=str(args.ledger),
        model_dir=str(args.model) if args.model else None,
        judge=args.judge,
    )


def cmd_audit(args: argparse.Namespace) -> int:
    from voxguard.engine import audit_lines, audit_partitioned, write_verdicts
    from voxguard.ingest.jsonl import read_jsonl
    from voxguard.schemas import VerdictStatus

    spec = _engine_spec(args)
    parsed = read_jsonl(args.calls)
    res = audit_partitioned(spec, parsed, args.workers) if args.workers > 1 else audit_lines(spec(), parsed)
    out = Path(args.out)
    path = write_verdicts(res.verdicts, out / "verdicts.jsonl")
    new_alerts = 0
    if args.sink:
        from voxguard.sink import AlertSink

        with AlertSink(args.sink) as sink:
            new_alerts = sum(sink.write_verdict(v) for v in res.verdicts)
    counts = {s.value: res.count(s) for s in VerdictStatus}
    print(json.dumps({"verdicts": str(path), "records": res.n_records, "duplicates": res.n_duplicates,
                      "status_counts": counts, "new_alerts": new_alerts}, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from voxguard.canonical import canonical_json
    from voxguard.metrics import evaluate_verdicts
    from voxguard.policy import load_policy_set
    from voxguard.policy.loader import default_policy_path
    from voxguard.schemas import CallLabel, CallVerdict

    def read(path: str, model):
        return [model.model_validate_json(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]

    policy_ids = [p.id for p in load_policy_set(args.policies or default_policy_path()).policies]
    report = evaluate_verdicts(read(args.verdicts, CallVerdict), read(args.labels, CallLabel), policy_ids)
    text = canonical_json(report)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from voxguard.ingest.api import create_app

    if not args.ledger:  # bootstrap a seeded demo ledger + model so the API is usable out of the box
        from voxguard.datagen import TRAIN_FAMILIES, GenConfig, generate, write_dataset
        from voxguard.ml import TurnClassifier

        work = Path(tempfile.mkdtemp(prefix="voxguard-serve-"))
        ds = generate(GenConfig(seed=7, n_calls=600, split="train", families=TRAIN_FAMILIES))
        paths = write_dataset(ds, work / "data")
        TurnClassifier.train(ds.turn_examples, seed=7).save(work / "model")
        args.ledger, args.model = str(paths["ledger"]), str(work / "model")
        logger.info("bootstrapped demo ledger/model in %s (sample calls: %s)", work, paths["calls"])
    sink = None
    if args.sink:
        from voxguard.sink import AlertSink

        sink = AlertSink(args.sink)
    app = create_app(_engine_spec(args)(), sink=sink)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_validate_policies(args: argparse.Namespace) -> int:
    from voxguard.errors import PolicyConfigError
    from voxguard.policy import load_policy_set
    from voxguard.policy.loader import default_policy_path

    try:
        ps = load_policy_set(args.path or default_policy_path())
    except PolicyConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"OK: {ps.name} - {len(ps.policies)} policies, {len(ps.predicates)} predicates, "
          f"fingerprint {ps.fingerprint()[:16]}")
    for p in ps.policies:
        print(f"  {p.id}  {p.type.value:<16} {p.severity.value:<8} {p.action.value:<15} {p.name}")
    return 0


# ---- parser ----------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxguard", description="Policy-as-code safety auditor for voice agents")
    parser.add_argument("--version", action="version", version=f"voxguard {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="end-to-end run: generate -> train -> audit -> evaluate -> bench -> report")
    p.add_argument("--out", default="reports")
    p.add_argument("--quick", action="store_true", help="smaller corpora (smoke test)")
    p.add_argument("--judge", choices=["none", "anthropic"], default="none")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int)
    p.add_argument("--policies")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("generate", help="seeded synthetic calls + ledger + ground-truth labels")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-calls", type=int, default=500)
    p.add_argument("--split", default="sample")
    p.add_argument("--families", default="train", help="'train', 'oot' or a comma list like A,B")
    p.add_argument("--corrupt-rate", type=float, default=0.01)
    p.add_argument("--adversarial-rate", type=float, default=0.25)
    p.add_argument("--label-noise", type=float, default=0.0)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train + calibrate the turn classifier")
    p.add_argument("--turns", required=True, help="turns.jsonl from `voxguard generate`")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibration", choices=["isotonic", "sigmoid", "none"], default="isotonic")
    p.set_defaults(func=cmd_train)

    for name, func, helptext in (("audit", cmd_audit, "audit a JSONL file of calls"),
                                 ("serve", cmd_serve, "run the streaming audit API")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--ledger", required=(name == "audit"))
        p.add_argument("--policies")
        p.add_argument("--model", help="directory written by `voxguard train`")
        p.add_argument("--judge", choices=["none", "anthropic"], default="none")
        p.add_argument("--sink", help="SQLite alert store path")
        p.set_defaults(func=func)
    audit_p = sub.choices["audit"]
    audit_p.add_argument("--calls", required=True)
    audit_p.add_argument("--out", default="reports")
    audit_p.add_argument("--workers", type=int, default=1)
    serve_p = sub.choices["serve"]
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8080)

    p = sub.add_parser("evaluate", help="score verdicts against ground-truth labels")
    p.add_argument("--verdicts", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--policies")
    p.add_argument("--out")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("validate-policies", help="validate a policy pack and list its policies")
    p.add_argument("path", nargs="?")
    p.set_defaults(func=cmd_validate_policies)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_io(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Commands for offline log inspection. Nothing in this package commands a device."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from . import Model, Settings, analyze, compare, fit, read_csv, scan
from .demo import generate
from .report import write_report


def _columns(text: str) -> tuple[str, ...]:
    result = tuple(name.strip() for name in text.split(","))
    if not result or not all(result):
        raise argparse.ArgumentTypeError("supply comma-separated columns")
    return result


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Measure what a robot did after a recorded request.")
    commands = p.add_subparsers(dest="action", required=True)
    sample = commands.add_parser("demo", help="generate a two-joint log, scan and offline report")
    sample.add_argument("--out", type=Path, default=Path("stopfit-demo"))
    read = commands.add_parser("analyze", help="measure requests or find natural pauses")
    replay = commands.add_parser("scan", help="estimate response along another recorded trajectory")
    test = commands.add_parser("compare", help="check a later cohort for larger responses")
    commands.add_parser("holds", help="inspect drift after a flat command in CSV or Parquet")
    commands.add_parser("diff", help="check timing and gain changes on repeated commands")
    for sub in (read, replay, test):
        sub.add_argument("reference", type=Path, help="position CSV")
        sub.add_argument("--out", type=Path, default=Path("stopfit-report"))
        sub.add_argument("--events", type=Path, help="separate CSV of request times (run,time_s)")
        sub.add_argument("--time", default="time_s", help="time column in seconds")
        sub.add_argument("--stop", help="require a specific 0/1 column (default detects stop)")
        sub.add_argument("--joints", type=_columns, help="comma-separated joint columns in radians")
        sub.add_argument(
            "--xyz", type=_columns, help="three comma-separated point columns in metres"
        )
        sub.add_argument("--joint-tol", type=float, default=0.02, help="rest threshold in rad/s")
        sub.add_argument("--point-tol", type=float, default=0.005, help="rest threshold in m/s")
        sub.add_argument("--dwell-ms", type=float, default=100, help="minimum quiet period")
        sub.add_argument("--history-ms", type=float, default=65, help="trailing speed window")
        sub.add_argument(
            "--horizon-ms", type=float, default=1000, help="request measurement window"
        )
        sub.add_argument(
            "--gap-ms", type=float, default=55, help="maximum interval between samples"
        )
        sub.add_argument(
            "--coverage", type=float, default=0.90, help="nominal run coverage [0.5, 0.999]"
        )
    read.add_argument(
        "--pauses", action="store_true", help="ignore any labels and find natural pauses"
    )
    read.add_argument(
        "--lookback-ms", type=float, default=400, help="peak search before natural pauses"
    )
    replay.add_argument("query", type=Path, help="motion CSV with the same position columns")
    replay.add_argument("--stride", type=int, default=1, help="estimate once every N samples")
    test.add_argument("trial", type=Path, help="new labelled CSV with distinct run names")
    test.add_argument("--trial-events", type=Path, help="separate request times for the new batch")
    test.add_argument(
        "--alpha", type=float, default=0.01, help="one-sided family threshold, default 0.01"
    )
    return p


def _run(args: argparse.Namespace) -> int:
    model: Model | None
    comparison = None
    demo = args.action == "demo"
    if demo:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError("use a new or empty --out directory for the demo")
        reference, query = generate(args.out)
        results = analyze(read_csv(reference))
        model = fit(results)
        estimates = scan(model, read_csv(query))
    else:
        if not 0.5 <= args.coverage <= 0.999:
            raise ValueError("coverage must be in [0.5, 0.999]")
        settings = Settings(
            joint_tol=args.joint_tol,
            point_tol=args.point_tol,
            dwell_s=args.dwell_ms / 1000,
            history_s=args.history_ms / 1000,
            horizon_s=args.horizon_ms / 1000,
            gap_s=args.gap_ms / 1000,
            lookback_s=getattr(args, "lookback_ms", 400) / 1000,
        )
        columns = dict(time=args.time, joints=args.joints, xyz=args.xyz)
        ref = read_csv(
            args.reference,
            events=args.events,
            stop=args.stop,
            pauses=getattr(args, "pauses", False),
            **columns,
        )
        results = analyze(ref, settings)
        if args.action == "compare":
            trial = read_csv(args.trial, events=args.trial_events, stop=args.stop, **columns)
            release = analyze(trial, settings)
            model, comparison = compare(results, release, coverage=args.coverage, alpha=args.alpha)
            results = release
        else:
            model = fit(results, args.coverage) if ref.labelled else None
        estimates = None
        if args.action == "scan":
            if model is None:
                raise ValueError("scan requires labelled stop requests in the reference")
            candidate = read_csv(args.query, pauses=True, **columns)
            estimates = scan(model, candidate, args.stride)

    summary = write_report(
        args.out, results, model, estimates, synthetic=demo, comparison=comparison
    )
    print(summary["observation"])
    print(
        f"{summary['n_runs']} runs  |  {summary['n_measured']}/{summary['n_events']} measured"
        f"  |  {summary['n_gaps']} gaps"
    )
    for key, stats in summary["measured"].items():
        print(
            f"  {key:<16} median {stats['p50']:.5g}  p95 {stats['p95']:.5g}  max {stats['max']:.5g}"
        )
    if model is not None:
        for mode, profile in model.profiles.items():
            print(f"  {mode} model: {profile.status}")
    if estimates is not None:
        print(
            f"  Estimated {summary['scan']['n_estimated']}/{len(estimates)} query states. "
            "Other states have no estimate."
        )
    print(f"Open {args.out / 'report.html'}")
    print("Offline evidence only. No physical bounds or safety rating.")
    if comparison is not None:
        print(f"Comparison: {comparison.status}")
        return 0 if comparison.status == "no_shift_detected" else 3
    if estimates is not None and not demo:
        accounted = {"estimated", "short_history", "weak_entry"}
        complete = any(r["status"] == "estimated" for r in estimates) and all(
            r["status"] in accounted for r in estimates
        )
        return 0 if complete else 3
    if not results.events or summary["n_events"] != summary["n_measured"]:
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv[:1] == ["diff"]:
            from .diff import main as diff_main

            return diff_main(argv[1:])
        if argv[:1] == ["holds"]:
            from .holds import main as holds_main

            return holds_main(argv[1:])
        return _run(_parser().parse_args(argv))
    except (OSError, ValueError, csv.Error, ArithmeticError) as e:
        print(f"stopfit: {e}", file=sys.stderr)
        return 2

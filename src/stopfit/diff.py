"""CLI and portable, offline artifacts for paired replay comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import numpy as np

from .holds import _cell
from .paired import Record, ReplayLimits, compare_replays


def _demo(out: Path) -> tuple[Path, Path]:
    """An under-reaching elbow improves its amplitude but responds later."""
    names = (
        "right_elbow",
        "right_wrist",
        "right_shoulder",
        "left_elbow",
        "left_wrist",
        "left_shoulder",
    )
    t = np.arange(2401) / 200
    freq = np.array([0.29, 0.47, 0.23, 0.42, 0.26, 0.35])

    def command(times):
        phase = times[:, None] * 2 * np.pi * freq
        return 0.6 * np.sin(phase) + 0.14 * np.sin(2.3 * phase + 1) + 0.07 * np.sin(5.1 * phase)

    old = command(t - 0.02)
    old[:, 0] *= 0.78
    new = old.copy()
    new[:, 0] = 0.975 * command(t - 0.06)[:, 0]
    new[:, 1] = command(t - 0.048)[:, 1]
    new[:, 4] = command(t - np.where(t < 8, 0.02, 0.09))[:, 4]
    new[:, 5] *= 0.92
    before, after = out / "before.csv", out / "after.csv"
    for path, values in ((before, old), (after, new)):
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", *("q_" + s for s in names), *("cmd_" + s for s in names)])
            writer.writerows(np.column_stack((t, values, command(t))).round(9))
    return before, after


def _save(report: Record, out: Path) -> None:
    blob = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    html = files("stopfit").joinpath("diff.html").read_text(encoding="utf-8")
    fields = [
        "run",
        "axis",
        "index",
        "status",
        "reason",
        "exceeded",
        "delay_ms",
        "gain_pct",
        "bias_pct",
        "residual_pct",
        "peak_residual_pct",
        "before_rmse",
        "after_rmse",
        "max_command_error",
        "step_s",
        "samples",
        "span",
        "center",
        "fit_pct",
    ]
    with (out / "diff.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["rows"]:
            data = {key: row.get(key) for key in fields}
            for key in ("run", "axis"):
                data[key] = _cell(data[key])
            data["exceeded"] = ",".join(data["exceeded"] or [])
            writer.writerow(data)
    with (out / "diff.json").open("x", encoding="utf-8") as stream:
        stream.write(blob + "\n")
    with (out / "report.html").open("x", encoding="utf-8") as stream:
        stream.write(html.replace("__DIFF_DATA__", blob.replace("<", "\\u003c")))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stopfit diff", description="Compare position responses to the same command replay."
    )
    parser.add_argument(
        "before", type=Path, nargs="?", help="reference CSV, LeRobot table or ROS 2 bag"
    )
    parser.add_argument("after", type=Path, nargs="?", help="later CSV, LeRobot table or ROS 2 bag")
    parser.add_argument("--demo", action="store_true", help="generate two synthetic replays")
    parser.add_argument("--out", type=Path, default=Path("stopfit-diff"))
    parser.add_argument("--topic", help="JointTrajectoryControllerState topic in both ROS 2 bags")
    parser.add_argument("--axes", help="comma-separated zero-based indices to evaluate")
    parser.add_argument(
        "--interpolation",
        choices=("linear", "cubic"),
        default="linear",
        help="reference position interpolation (default: linear; cubic for smooth motion only)",
    )
    defaults = ReplayLimits()
    for key, description in (
        ("delay_ms", "maximum absolute change in timing, milliseconds"),
        ("gain_pct", "maximum absolute change in gain, percent"),
        ("bias_pct", "maximum absolute shift at the median, percent of reference span"),
        ("residual_pct", "maximum post-fit RMS error, percent of reference span"),
        ("search_ms", "search radius for positive and negative shifts, milliseconds"),
        ("command_tol", "maximum absolute command mismatch in input units"),
    ):
        value = getattr(defaults, key)
        parser.add_argument(
            "--" + key.replace("_", "-"),
            type=float,
            default=value,
            help=f"{description} ({value:g})",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.demo:
            if args.before is not None or args.after is not None or args.topic is not None:
                raise ValueError("use --demo without input files")
        elif args.before is None or args.after is None:
            raise ValueError("supply before and after logs, or use --demo")
        limits = ReplayLimits(
            delay_ms=args.delay_ms,
            gain_pct=args.gain_pct,
            bias_pct=args.bias_pct,
            residual_pct=args.residual_pct,
            search_ms=args.search_ms,
            command_tol=args.command_tol,
        )
        axes = [int(s) for s in args.axes.split(",")] if args.axes is not None else None
        out = args.out
        targets = ["diff.csv", "diff.json", "report.html"]
        if args.demo:
            targets.extend(["before.csv", "after.csv"])
        if any((out / n).exists() or (out / n).is_symlink() for n in targets):
            raise ValueError("output already exists, choose a fresh --out directory")
        if args.demo:
            out.mkdir(exist_ok=True, parents=True)
            args.before, args.after = _demo(out)
        assert args.before is not None and args.after is not None
        report = compare_replays(
            args.before,
            args.after,
            limits=limits,
            axes=axes,
            topic=args.topic,
            interpolation=args.interpolation,
        )
        report["synthetic"] = bool(args.demo)
        out.mkdir(exist_ok=True, parents=True)
        _save(report, out)
    except (ValueError, OSError, TypeError, ArithmeticError, csv.Error) as exc:
        print(f"stopfit diff: {exc}", file=sys.stderr)
        return 2
    prefix = "Synthetic example" if args.demo else "Paired replay"
    c = report["counts"]
    print(
        f"{prefix} · {report['status']} · {report['runs']} runs · "
        f"{c.get('exceeded', 0)} exceeded · {c.get('incomplete', 0)} incomplete · "
        f"{c.get('within', 0)} within limits"
    )
    priority = {"exceeded": 0, "incomplete": 1, "within": 2}

    def signed(value: float) -> str:
        return f"{value:+.2f}" if abs(value) >= 0.005 else "+0.00"

    for row in sorted(report["rows"], key=lambda r: priority[r["status"]])[:10]:
        result = row["reason"] or (
            f"{signed(row['delay_ms'])} ms  gain {signed(row['gain_pct'])}%  "
            f"bias {signed(row['bias_pct'])}%  residual {row['residual_pct']:.2f}%"
        )
        print(f"  {row['status']:10}  run {row['run']!r}  {row['axis']!r}  {result}")
    print(f"See {out / 'report.html'}. Relative timing only. No hardware or safety assessment.")
    return 0 if args.demo or report["status"] == "within" else 3

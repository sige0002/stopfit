"""Measure what happened while the recorded reference was unchanged.

Episodes of equal commands are an observational diagnostic. Commands may be
rounded, held by a logger, or replayed. These events never train a stop model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable, Iterator, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
Row = tuple[str, float, Sequence[float], Sequence[float]]
Record = dict[str, Any]


def _csv(path: Path) -> tuple[list[str], Iterator[Row]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(set(header)) != len(header) or "time_s" not in header:
        raise ValueError("expected unique CSV headers including time_s")
    names = [field[2:] for field in header if field.startswith("q_")]
    commands = [field[4:] for field in header if field.startswith("cmd_")]
    if not names or "" in names or set(commands) != set(names):
        raise ValueError("pair each q_NAME column with one cmd_NAME column")

    def rows() -> Iterator[Row]:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for index, r in enumerate(csv.DictReader(stream), 2):
                try:
                    if None in r or None in r.values():
                        raise ValueError("column count changed")
                    yield (
                        r.get("run", "0"),
                        float(r["time_s"]),
                        [float(r["q_" + n]) for n in names],
                        [float(r["cmd_" + n]) for n in names],
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"bad CSV row {index}") from exc

    return names, rows()


def _parquet(source: Path) -> tuple[list[str], Iterator[Row]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("install stopfit[parquet] to open LeRobot data") from exc

    paths = sorted((source / "data").rglob("*.parquet")) if source.is_dir() else [source]
    if not paths:
        raise ValueError("expected a LeRobot root with data/**/*.parquet")
    columns = ["episode_index", "timestamp", "observation.state", "action"]

    def rows() -> Iterator[Row]:
        for path in paths:
            with pq.ParquetFile(path) as reader:
                if not set(columns).issubset(reader.schema_arrow.names):
                    raise ValueError(f"{path.name} needs {', '.join(columns)}")
                for batch in reader.iter_batches(columns=columns, batch_size=16384):
                    cols = batch.to_pydict()
                    for run, time_s, q, cmd in zip(*(cols[n] for n in columns), strict=True):
                        if (
                            type(run) is not int
                            or not isinstance(q, list)
                            or not isinstance(cmd, list)
                        ):
                            raise ValueError("expected an integer episode_index and vector signals")
                        yield str(run), time_s, q, cmd

    return [], rows()


def _runs(rows: Iterable[Row]) -> Iterator[tuple[str, Matrix, Matrix, Matrix]]:
    seen: set[str] = set()
    current = ""
    t: list[float] = []
    q: list[Sequence[float]] = []
    cmd: list[Sequence[float]] = []
    dimension: int | None = None
    for run, time_s, state, action in rows:
        if not run.strip() or time_s is None or not math.isfinite(time_s):
            raise ValueError("expected a nonempty run and a finite timestamp")
        if current != run:
            if run in seen:
                raise ValueError("rows for each run must be contiguous")
            if t:
                yield current, np.array(t, float), np.array(q, float), np.array(cmd, float)
            t, q, cmd = [], [], []
            current = run
            seen.add(run)
        if t and time_s <= t[-1]:
            raise ValueError("time must increase within each run")
        if dimension is None:
            dimension = len(state)
        if not dimension or len(action) != dimension or len(state) != dimension:
            raise ValueError("expected equally sized, aligned action and state vectors")
        t.append(time_s)
        q.append(state)
        cmd.append(action)
    if not t:
        raise ValueError("no samples in input")
    yield current, np.array(t, float), np.array(q, float), np.array(cmd, float)


def _events(
    run: str,
    t: Matrix,
    q: Matrix,
    cmd: Matrix,
    window: float,
    max_gap: float | None,
    keep: int,
) -> Iterator[Record]:
    if len(t) < 4:
        return
    dt = np.diff(t)
    gap_limit = float(np.median(dt) * 2.5) if max_gap is None else max_gap
    # Reject windows spanning gaps, including the edge into the hold. Starting
    # in a hold does not tell us when the last change was made.
    changes = np.flatnonzero(np.any(cmd[1:] != cmd[:-1], axis=1)) + 1
    starts = changes[np.diff(np.r_[changes, len(t)]) >= 3]
    for start in starts:
        # LeRobot timestamps often round to float32. Allow at most a tiny
        # fraction of the window when comparing a timestamp to its endpoint.
        eps = min(window * 1e-4, 1e-5, 0.01 * gap_limit)
        last = int(np.searchsorted(t, t[start] + window - eps))
        if last >= len(t) or last - start < 2:
            continue
        if np.any(cmd[start + 1 : last + 1] != cmd[start]):
            continue
        gap_eps = min(eps, 1e-4 * gap_limit)
        if np.max(dt[start - 1 : last]) > gap_limit + gap_eps:
            continue
        # Keep the measured samples inside the window. A later sample may
        # witness a long enough hold but does not contribute to the reported peak.
        if t[last] - t[start] > window + eps:
            last -= 1
        if last - start < 2:
            continue
        with np.errstate(over="raise", invalid="raise"):
            displacement = q[start : last + 1] - q[start]
        peak_indices = np.abs(displacement).argmax(axis=0)
        peaks = np.abs(displacement[peak_indices, np.arange(len(peak_indices))])
        winner = int(np.argmax(peaks))
        trace_indices = np.unique(
            np.r_[np.linspace(0, last - start, keep, dtype=int), peak_indices]
        )
        yield {
            "run": run,
            "start_index": int(start),
            "time_s": float(t[start]),
            "sample_span_s": float(t[last] - t[start]),
            "samples": int(last - start + 1),
            "peak": float(peaks[winner]),
            "axis": winner,
            "terminal": bool(start == changes[-1]),
            "flat_state": bool(peaks[winner] == 0),
            "peak_by_axis": peaks.tolist(),
            "peak_after_s": (t[start + peak_indices] - t[start]).tolist(),
            "final_by_axis": displacement[-1].tolist(),
            "trace": {
                "time_s": (t[start + trace_indices] - t[start]).tolist(),
                "displacement": displacement[trace_indices].T.tolist(),
            },
        }


def measure_holds(
    source: Path | str,
    *,
    window: float = 0.4,
    axes: Sequence[int] | None = None,
    max_gap: float | None = None,
) -> Record:
    """Find exact command plateaus. Use aligned, same-unit position channels.

    LeRobot axis numbers are zero-based. CSV axis numbers follow q_* column
    order. Measurement starts at the first sample of each new command value.
    """
    if not math.isfinite(window) or window <= 0:
        raise ValueError("window must be finite and positive")
    if max_gap is not None and (not math.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("max-gap must be finite and positive")
    path = Path(source)
    if path.is_dir() or path.suffix.lower() == ".parquet":
        names, rows = _parquet(path)
    else:
        names, rows = _csv(path)
    events: list[Record] = []
    total = runs = 0
    selected: list[int] = []
    for run, t, q, cmd in _runs(rows):
        if q.ndim != 2 or cmd.ndim != 2 or not (np.isfinite(q).all() and np.isfinite(cmd).all()):
            raise ValueError("positions and commands must be finite vectors")
        if not selected:
            selected = list(range(q.shape[1])) if axes is None else list(axes)
            if (
                not selected
                or len(set(selected)) != len(selected)
                or any(type(i) is not int or not 0 <= i < q.shape[1] for i in selected)
            ):
                raise ValueError("axes must be distinct zero-based column indices in range")
            if not names:
                names = [f"axis {i}" for i in range(q.shape[1])]
        total += len(t)
        runs += 1
        events.extend(_events(run, t, q[:, selected], cmd[:, selected], window, max_gap, 100))
    return {
        "kind": "unchanged_reference",
        "runs": runs,
        "rows": total,
        "window_s": window,
        "max_gap_s": max_gap,
        "selected": selected,
        "names": [names[i] for i in selected],
        "events": sorted(events, key=lambda e: -e["peak"]),
    }


def _cell(text: str) -> str:
    """Keep untrusted labels as text in spreadsheet programs."""
    if text.lstrip().startswith(("+", "=", "-", "@")) or text.startswith(("\t", "\n", "\r")):
        return "'" + text
    return text


def save_holds(report: Record, out: Path) -> None:
    """Write the observations in long form plus a self-contained HTML inspector."""
    data = json.dumps(report, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    template = files("stopfit").joinpath("holds.html").read_text("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / n for n in ("holds.json", "holds.csv", "index.html")]
    if any(p.exists() or p.is_symlink() for p in paths):
        raise ValueError("output files already exist, choose a new --out directory")
    with paths[1].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "run",
                "start_index",
                "time_s",
                "sample_span_s",
                "samples",
                "terminal",
                "flat_state",
                "axis_index",
                "name",
                "peak_abs",
                "peak_after_s",
                "final_signed",
            ]
        )
        for event in report["events"]:
            for i, name in enumerate(report["names"]):
                writer.writerow(
                    [
                        _cell(event["run"]),
                        event["start_index"],
                        event["time_s"],
                        event["sample_span_s"],
                        event["samples"],
                        event["terminal"],
                        event["flat_state"],
                        report["selected"][i],
                        _cell(name),
                        event["peak_by_axis"][i],
                        event["peak_after_s"][i],
                        event["final_by_axis"][i],
                    ]
                )
    with paths[0].open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    with paths[2].open("x", encoding="utf-8") as stream:
        stream.write(template.replace("__HOLDS_DATA__", data.replace("<", "\\u003c")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stopfit holds",
        description="Measure sampled motion during unchanged position commands. No stop labels inferred.",
    )
    parser.add_argument("input", type=Path, help="CSV, LeRobot data Parquet or local dataset root")
    parser.add_argument("--window", type=float, default=0.4, help="seconds from hold onset (0.4)")
    parser.add_argument("--max-gap", type=float, help="maximum sample interval in seconds")
    parser.add_argument("--axes", help="comma-separated zero-based indices, same units and order")
    parser.add_argument("--out", type=Path, default=Path("holds"))
    opts = parser.parse_args(argv)
    try:
        axes = [int(a) for a in opts.axes.split(",")] if opts.axes is not None else None
        report = measure_holds(opts.input, window=opts.window, axes=axes, max_gap=opts.max_gap)
        save_holds(report, opts.out)
    except (OSError, ValueError, TypeError, ArithmeticError, csv.Error) as exc:
        print(f"stopfit holds: {exc}", file=sys.stderr)
        return 2
    events = report["events"]
    print(f"{report['runs']} runs, {len(events)} unchanged reference windows")
    if events:
        first = events[0]
        print(
            f"Largest sampled excursion {first['peak']:.6g} in input units, "
            f"run {first['run']!r} at {first['time_s']:.6g} s"
        )
    print(f"Recorded plateaus only. No brake performance inferred. See {opts.out / 'index.html'}")
    return 0 if events else 3

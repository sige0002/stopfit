"""Deterministic local artefacts. No browser dependencies or network requests."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import numpy as np

from .compare import Comparison
from .measure import Analysis, Event
from .model import Model

METRICS = ("rest_ms", "peak_rad", "peak_mm", "lag_ms", "decel_rad_s2", "decel_m_s2")
PLOT_LIMIT = 1_200
PREDICTION_LIMIT = 10_000


def _quantiles(rows: list[dict], metrics: tuple[str, ...]) -> dict:
    estimates = {}
    for key in metrics:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            estimates[key] = dict(
                count=len(values),
                p50=float(np.median(values)),
                p95=float(np.quantile(values, 0.95)),
                max=max(values),
            )
    return estimates


def _highest(rows: list[dict], metrics: tuple[str, ...]) -> dict:
    result = {}
    for key in metrics:
        valid = [row for row in rows if row.get(key) is not None]
        if valid:
            top = max(valid, key=lambda r: r[key])
            result[key] = {k: top[k] for k in ("run", "time_s", key)}
    return result


def summarize(
    analysis: Analysis,
    model: Model | None = None,
    predictions: list[dict] | None = None,
    *,
    synthetic: bool = False,
) -> dict:
    """Summaries are conditional on measured events. Status counts include all requests."""
    trace = analysis.trace
    records = [e.record(trace) for e in analysis.events]
    gaps_by_run = [float(np.diff(r.time_s).max()) for r in trace.runs]
    summary = {
        "schema": 1,
        "synthetic": synthetic,
        "kind": "request" if trace.labelled else "pause",
        "n_runs": len(trace.runs),
        "n_samples": sum(len(r.time_s) for r in trace.runs),
        "n_gaps": analysis.gaps,
        "largest_interval_ms": 1000 * max(gaps_by_run),
        "n_events": len(records),
        "n_measured": len(analysis.measured),
        "statuses": dict(Counter(e.status for e in analysis.events)),
        "fits": dict(Counter(e.profile.status for e in analysis.measured if e.profile is not None)),
        "measured": _quantiles(records, METRICS),
        "largest_observed": _highest(records, METRICS[:3]),
        "observation": (
            "Measured from recorded requests to the first sustained low-motion window."
            if trace.labelled
            else "Natural pauses only. Peak-speed anchors are not stop requests."
        ),
        "scope": (
            "Offline log diagnostics only. Results depend on sampling, definitions and "
            "recorded conditions. A prediction band is not a physical bound or a safety rating."
        ),
        "settings": asdict(analysis.settings),
        "joints": trace.joints,
        "has_point": trace.has_point,
        "has_payload": trace.has_payload,
        "profiles": [] if model is None else [p.describe() for p in model.profiles.values()],
    }
    if predictions is not None:
        summary["scan"] = {
            "n_states": len(predictions),
            "n_estimated": sum(r["status"] == "estimated" for r in predictions),
            "statuses": dict(Counter(r["status"] for r in predictions)),
            "largest_estimates": _highest(predictions, METRICS[:3]),
            "scope": "Supported states only. No simultaneous coverage claim over a scanned path.",
        }
    return summary


def _cell(value):
    # Run and mode are user-supplied strings. Protect common spreadsheet imports.
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow([_cell(k) for k in keys] or ["run", "time_s", "status"])
        for row in rows:
            writer.writerow([_cell(row.get(key)) for key in keys])


def _series(event: Event, analysis: Analysis) -> dict | None:
    """Keep full-resolution metrics. Thin only the previewed time series."""
    if event.confirmed_ms is None or event.state is None:
        return None
    run = event.run
    k = event.state.index
    t = run.time_s
    start = int(np.searchsorted(t, event.time_s - 0.080))
    stop = min(len(t), int(np.searchsorted(t, event.time_s + event.confirmed_ms / 1000)) + 1)
    xyz, n = analysis.trace.has_point, len(analysis.trace.joints)
    p = run.positions[start:stop]
    tau = t[start:stop]
    fraction = (event.time_s - t[k]) / (t[k + 1] - t[k])
    origin = run.positions[k] + fraction * (run.positions[k + 1] - run.positions[k])
    cols = slice(n, None) if xyz else slice(None, n)
    delta = p[:, cols] - origin[cols]
    v = np.diff(delta, axis=0) / np.diff(tau)[:, None]
    if xyz:
        dist = np.linalg.norm(delta, axis=1) * 1000
        speed = np.linalg.norm(v, axis=1)
    else:
        dist = np.max(np.abs(delta), axis=1)
        speed = np.max(np.abs(v), axis=1)
    rel = (tau - event.time_s) * 1000
    indices = np.arange(len(rel))
    if len(indices) > 160:
        indices = np.unique(
            np.r_[
                np.linspace(0, len(rel) - 1, 158, dtype=int), np.argmax(dist), np.argmax(speed) + 1
            ]
        )
    return dict(
        ms=np.round(rel[indices], 5).tolist(),
        distance=np.round(dist[indices], 8).tolist(),
        speed=np.round(np.r_[speed[0], speed][indices], 8).tolist(),
    )


def _preview(rows: list[dict], key: str, cap: int) -> list[int]:
    if len(rows) <= cap:
        return list(range(len(rows)))
    worst = max(range(len(rows)), key=lambda i: rows[i].get(key) or -1.0)
    return sorted(set(np.linspace(0, len(rows) - 1, cap - 1, dtype=int).tolist()) | {worst})


def _html(summary: dict, analysis: Analysis, records: list[dict], predictions: list[dict]) -> str:
    key = "peak_mm" if analysis.trace.has_point else "peak_rad"
    preview = []
    for i in _preview(records, key, PLOT_LIMIT):
        preview.append(
            dict(**records[i], index=i + 1, series=_series(analysis.events[i], analysis))
        )
    query = [predictions[i] for i in _preview(predictions, key, PREDICTION_LIMIT)]
    data = json.dumps(
        dict(summary=summary, events=preview, scan=query),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    safe = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = files("stopfit").joinpath("report.html").read_text(encoding="utf-8")
    return template.replace("__STOPFIT_DATA__", safe)


def write_report(
    directory: Path | str,
    analysis: Analysis,
    model: Model | None = None,
    predictions: list[dict] | None = None,
    *,
    synthetic: bool = False,
    comparison: Comparison | None = None,
) -> dict:
    """Write a new local report directory. Existing reports are never overwritten."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for filename in (
        "events.csv",
        "predictions.csv",
        "comparison.csv",
        "summary.json",
        "report.html",
    ):
        artifact = out / filename
        if artifact.exists() or artifact.is_symlink():
            raise FileExistsError(f"{artifact} already exists. Select a new output directory.")
    summary = summarize(analysis, model, predictions, synthetic=synthetic)
    if comparison is not None:
        summary["comparison"] = comparison.describe()
    records = [e.record(analysis.trace) for e in analysis.events]
    html = _html(summary, analysis, records, predictions or [])
    serial = json.dumps(summary, indent=2, allow_nan=False)
    _csv(out / "events.csv", records)
    if comparison is not None:
        _csv(out / "comparison.csv", comparison.rows)
    if predictions is not None:
        _csv(out / "predictions.csv", predictions)
    with (out / "report.html").open("x", encoding="utf-8") as file:
        file.write(html)
    with (out / "summary.json").open("x", encoding="utf-8") as file:
        file.write(serial + "\n")
    return summary

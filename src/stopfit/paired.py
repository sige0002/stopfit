"""Compare position responses to a repeated command. Everything runs offline."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .holds import _csv, _parquet, _runs
from .trace import _finite

Array = NDArray[np.float64]
Record = dict[str, Any]


@dataclass(frozen=True)
class ReplayLimits:
    """Example CI tolerances. Percentages use the reference position span."""

    delay_ms: float = 20.0
    gain_pct: float = 5.0
    bias_pct: float = 5.0
    residual_pct: float = 5.0
    search_ms: float = 120.0
    command_tol: float = 1e-6

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            number = _finite(value, name)
            if not 0 <= number <= 1e8:
                raise ValueError(f"{name} must be nonnegative and at most 1e8")
            object.__setattr__(self, name, number)
        if not self.delay_ms < self.search_ms or self.search_ms < 0.001:
            raise ValueError("search_ms must exceed delay_ms and be at least 0.001")


@dataclass(frozen=True)
class _Log:
    t: Array
    q: Array
    command: Array


def _read(source: Path | str, topic: str | None) -> tuple[list[str], dict[str, _Log], str | None]:
    path = Path(source)
    use_parquet = path.is_dir() or path.suffix.lower() == ".parquet"
    if path.suffix.lower() in {".db3", ".mcap"} or (path / "metadata.yaml").is_file():
        from .ros import controller_rows

        names, bag_rows, topic = controller_rows(path, topic)
        rows = iter(bag_rows)
    elif topic is not None:
        raise ValueError("--topic requires ROS 2 bags")
    else:
        names, rows = _parquet(path) if use_parquet else _csv(path)
    records = {}
    for run, t, q, u in _runs(rows):
        for signal in (q, u):
            if signal.ndim != 2 or not np.isfinite(signal).all() or np.max(np.abs(signal)) > 1e10:
                raise ValueError("expected finite position and command vectors in range ±1e10")
        if np.max(np.abs(t)) > 1e11 or np.any(np.diff(t) < 1e-9):
            raise ValueError("check time units and resolution in seconds")
        if not names:
            names = [f"axis {j}" for j in range(q.shape[1])]
        records[run] = _Log(t - t[0], q, u)
    return names, records, topic


def _rms(x: Array) -> float:
    return math.sqrt(float(x @ x) / len(x))


def _check_pair(old: _Log, new: _Log, limits: ReplayLimits) -> Record:
    for log in (old, new):
        if len(log.t) < 96:
            return {"reason": "short_record"}
        dt = np.diff(log.t)
        if np.max(dt) > 2.5 * np.median(dt):
            return {"reason": "sample_gap"}
    dt_old = float(np.median(np.diff(old.t)))
    dt_new = float(np.median(np.diff(new.t)))
    step = max(dt_old, dt_new)
    if abs(old.t[-1] - new.t[-1]) > 0.5 * step:
        return {"reason": "duration_changed"}
    if step > 2 * min(dt_old, dt_new) + 1e-10:
        return {"reason": "rate_changed"}
    if limits.search_ms < 2 * step * 1000 - 1e-7:
        return {"reason": "coarse_clock"}
    # Compare both directions. A one-way check can miss a pulse on the faster clock.
    # Match all commands, including axes omitted from the output.
    worst = 0.0
    for a, b in ((old, new), (new, old)):
        for axis in range(a.q.shape[1]):
            predicted = np.interp(a.t, b.t, b.command[:, axis])
            worst = max(worst, float(np.max(np.abs(a.command[:, axis] - predicted))))
    return {
        "max_command_error": worst,
        "step_s": step,
        "reason": "command_changed" if worst > limits.command_tol else "",
    }


def _score(x: Array, y: Array) -> tuple[Array, Array, Array]:
    """Profile out gain and offset. Refit on the 92% smallest absolute residuals."""
    # Each row of x is a candidate time shift. Center first for nearly flat axes.
    dx = x - x.mean(axis=1, keepdims=True)
    slope = np.einsum("ij,j->i", dx, y - y.mean()) / np.maximum(
        np.einsum("ij,ij->i", dx, dx), 1e-20
    )
    residual = y - y.mean() - slope[:, None] * dx
    keep = max(3, int(0.92 * len(y)))
    cols = np.argpartition(np.abs(residual), keep - 1, axis=1)[:, :keep]
    a = np.take_along_axis(x, cols, axis=1)
    b = y[cols]
    mx, my = a.mean(axis=1), b.mean(axis=1)
    a -= mx[:, None]
    b -= my[:, None]
    gain = np.einsum("ij,ij->i", a, b) / np.maximum(np.einsum("ij,ij->i", a, a), 1e-20)
    bias = my - gain * mx
    r = b - gain[:, None] * a
    cost = np.sqrt(np.einsum("ij,ij->i", r, r) / keep)
    cost[gain <= 0] = np.inf
    return cost, gain, bias


def _sampler(t: Array, x: Array, interpolation: str) -> Callable[[Array], Array]:
    """Sample the earlier response. Command matching always uses linear interpolation."""
    if interpolation == "linear":
        return lambda query: np.interp(query, t, x)

    # Newton divided differences on actual timestamps. Use four neighboring
    # samples per interval, with one-sided stencils at the two ends.
    first = np.diff(x) / np.diff(t)
    second = np.diff(first) / (t[2:] - t[:-2])
    third = np.diff(second) / (t[3:] - t[:-3])

    def cubic(query: Array) -> Array:
        q = np.clip(query, t[0], t[-1])
        i = np.clip(np.searchsorted(t, q, side="right") - 2, 0, len(t) - 4)
        a = second[i] + (q - t[i + 2]) * third[i]
        b = first[i] + (q - t[i + 1]) * a
        return x[i] + (q - t[i]) * b

    return cubic


def _fit(
    sample: Callable[[Array], Array], t: Array, y: Array, radius: float, step: float
) -> Record:
    """Estimate y(t) = bias + gain * x(t - shift) on a fixed common interval."""
    if len(t) < 32:
        return {"reason": "short_record"}
    if len(t) > 4096:
        subset = np.linspace(0, len(t) - 1, 4096, dtype=int)
        t, y = t[subset], y[subset]
    if np.std(y) < 0.015:
        return {"reason": "little_motion"}

    def evaluate(shifts: Array) -> tuple[Array, Array, Array]:
        grid = t - shifts[:, None]
        return _score(sample(grid), y)

    # Include zero and both search endpoints. Refine each local minimum, because
    # periodic motion may admit multiple near-exact solutions between grid points.
    n = min(64, max(6, math.ceil(radius / step)))
    grid = np.linspace(-radius, radius, 2 * n + 1)
    costs, _, _ = evaluate(grid)
    minima = np.flatnonzero(
        np.isfinite(costs)
        & (costs <= np.r_[np.inf, costs[:-1]])
        & (costs <= np.r_[costs[1:], np.inf])
    )
    if not len(minima):
        return {"reason": "incompatible_response"}
    if len(minima) > 6:
        return {"reason": "ambiguous"}
    candidates = grid[minima]
    width = radius / n
    for _ in range(3):
        shifts = np.clip(candidates[:, None] + np.linspace(-width, width, 11), -radius, radius)
        scores, gains, offsets = evaluate(shifts.ravel())
        winners = scores.reshape(shifts.shape).argmin(axis=1) + 11 * np.arange(len(candidates))
        candidates = shifts.ravel()[winners]
        width *= 0.2
    i = int(winners[np.argmin(scores[winners])])
    shift = float(shifts.ravel()[i])
    score = float(scores[i])
    gain = float(gains[i])
    if not 0.2 < gain < 5 or score > 0.2 * float(np.std(y)):
        return {"reason": "incompatible_response"}
    # An affine ramp and its shifted copy differ only by an offset. A flat
    # profile, a comparable second minimum or an optimum at the boundary all
    # preclude an identifiable estimate within this search.
    far = np.abs(grid - shift) >= max(radius / 3, 2 * radius / n)
    other = winners[np.abs(candidates - shift) > 1.5 * radius / n]
    # A periodic alias may land exactly on the search grid while the true
    # shift falls between grid points. Allow one grid step of motion when
    # comparing the refined minima to avoid treating that tie as evidence.
    grid_error = width * _rms(np.diff(y) / np.diff(t))
    if costs[far].min(initial=np.inf) <= 1.12 * score + 1e-5 or scores[other].min(
        initial=np.inf
    ) <= 1.12 * score + max(1e-5, grid_error):
        return {"reason": "ambiguous"}
    if abs(shift) >= radius - width:
        return {"reason": "search_boundary"}
    return {
        "reason": "",
        "delay_ms": round(shift * 1000, 9),
        "gain_pct": 100 * (gain - 1),
        "bias_pct": 100 * float(offsets[i]),
        "fit_pct": 100 * score,
    }


def _polish(
    sample: Callable[[Array], Array], t: Array, y: Array, fit: Record, step: float, radius: float
) -> None:
    """Refine a unique whole-trace solution using a centered velocity estimate.

    Use a centered slope to reduce interpolation bias near sample boundaries.
    """
    delay = fit["delay_ms"] * 0.001
    gain = 1 + fit["gain_pct"] * 0.01
    bias = fit["bias_pct"] * 0.01
    for _ in range(2):
        time = t - delay
        a = sample(time)
        velocity = (sample(time + step) - sample(time - step)) * 0.5
        residual = y - (gain * a + bias)
        width = max(1e-7, 4.685 * 1.4826 * float(np.median(np.abs(residual - np.median(residual)))))
        weight = np.maximum(0.0, 1 - (residual / width) ** 2)
        design = np.column_stack((-gain * velocity, a, np.ones_like(t)))
        delta, _, rank, _ = np.linalg.lstsq(design * weight[:, None], residual * weight, rcond=1e-8)
        if rank != 3 or abs(delta[0]) > 0.5:
            return
        delay += step * float(delta[0])
        gain += float(delta[1])
        bias += float(delta[2])
        if abs(delay) >= radius or not 0.2 < gain < 5:
            return
    fit.update(delay_ms=round(delay * 1e3, 9), gain_pct=100 * (gain - 1), bias_pct=100 * bias)


def _preview(t: Array, q0: Array, q1: Array, cmd: Array, fitted: Array | None) -> Record:
    # Preserve the largest deviation when compressing long traces for the browser.
    error = q1 - (q0 if fitted is None else fitted)
    idx = np.unique(
        np.r_[np.linspace(0, len(t) - 1, min(241, len(t)), dtype=int), np.abs(error).argmax()]
    )
    return {
        "time_s": t[idx].tolist(),
        "before": q0[idx].tolist(),
        "after": q1[idx].tolist(),
        "command": cmd[idx].tolist(),
        "fit": None if fitted is None else fitted[idx].tolist(),
    }


def _axis(
    old: _Log,
    new: _Log,
    axis: int,
    limits: ReplayLimits,
    step: float,
    *,
    interpolation: str,
    preview: bool,
) -> Record:
    radius = 0.001 * limits.search_ms
    end = min(old.t[-1], new.t[-1])
    use = (new.t >= radius) & (new.t <= end - radius)
    t, q1 = new.t[use], new.q[use, axis]
    if len(t) < 96:
        return {"reason": "short_record"}
    q0 = _sampler(old.t, old.q[:, axis], interpolation)(t)
    cmd = new.command[use, axis]
    low, center, high = np.percentile(q0, [5, 50, 95])
    span = float(high - low)
    row: Record = {
        "samples": len(t),
        "span": span,
        "center": float(center),
        "before_rmse": _rms(cmd - q0),
        "after_rmse": _rms(cmd - q1),
    }
    if preview:
        row["trace"] = _preview(t, q0, q1, cmd, None)
    floor = 1e-10 * max(1.0, float(np.max(np.abs(q0))), float(np.max(np.abs(cmd))))
    if span <= floor or np.std(cmd) <= floor or np.std(q1) <= floor:
        return dict(row, reason="little_motion")
    if np.corrcoef(cmd, q0)[0, 1] < 0.5:
        return dict(row, reason="weak_tracking")
    x = (old.q[:, axis] - center) / span
    # A symmetric binomial filter reduces independent encoder noise in the
    # search. Report tracking and residual errors on the original measurements.
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    smooth_x = np.convolve(np.pad(x, 2, mode="edge"), kernel, mode="valid")
    smooth_y = np.convolve(
        np.pad((new.q[:, axis] - center) / span, 2, mode="edge"), kernel, mode="valid"
    )[use]
    smooth = _sampler(old.t, smooth_x, interpolation)
    global_fit = _fit(smooth, t, smooth_y, radius, step)
    parts = []
    for ids in np.array_split(np.arange(len(t)), 3):
        part = _fit(smooth, t[ids], smooth_y[ids], radius, step)
        parts.append(dict(part, start_s=float(t[ids[0]]), end_s=float(t[ids[-1]])))
    row["segments"] = parts
    valid = [p for p in parts if not p["reason"]]
    if global_fit["reason"]:
        return dict(row, reason=global_fit["reason"])
    if len(valid) < 2:
        return dict(row, reason="limited_support")
    if any(
        abs(p["delay_ms"] - global_fit["delay_ms"]) > max(15.0, 1.5e3 * step)
        or abs(p["gain_pct"] - global_fit["gain_pct"]) > 8
        for p in valid
    ):
        return dict(row, reason="variable_response")
    _polish(smooth, t, smooth_y, global_fit, step, radius)
    row.update(global_fit)
    shifted = _sampler(old.t, x, interpolation)(t - row["delay_ms"] * 0.001)
    fitted = center + span * ((1 + row["gain_pct"] / 100) * shifted + row["bias_pct"] / 100)
    row["residual_pct"] = 100 * _rms(q1 - fitted) / span
    row["peak_residual_pct"] = 100 * float(np.max(np.abs(q1 - fitted))) / span
    row["exceeded"] = [
        key
        for key in ("delay_ms", "gain_pct", "bias_pct", "residual_pct")
        if abs(row[key]) > getattr(limits, key) + 1e-9
    ]
    if preview:
        row["trace"] = _preview(t, q0, q1, cmd, fitted)
    return row


def compare_replays(
    before: Path | str,
    after: Path | str,
    *,
    limits: ReplayLimits = ReplayLimits(),
    axes: Sequence[int] | None = None,
    topic: str | None = None,
    preview: bool = True,
    interpolation: str = "linear",
) -> Record:
    """Compare two position replays paired by run ID and identical command history.

    Paths may be CSV, LeRobot Parquet or ROS 2 bags. See docs/replay-diff.md for the contract.
    A positive delay means that the second recording appears later than the first.
    Use interpolation="cubic" only for smooth measured motion. Commands always use linear.
    """
    if interpolation not in ("linear", "cubic"):
        raise ValueError("interpolation must be linear or cubic")
    names, first, old_topic = _read(before, topic)
    other, second, new_topic = _read(after, topic)
    if names != other:
        raise ValueError("use the same axes, labels and order in both logs")
    selected = list(range(len(names))) if axes is None else list(axes)
    if (
        not selected
        or any(type(i) is not int or not 0 <= i < len(names) for i in selected)
        or len(selected) != len(set(selected))
    ):
        raise ValueError("axes must be distinct zero-based indices in range")
    rows = []
    for run in dict.fromkeys([*first, *second]):
        old, new = first.get(run), second.get(run)
        if old is None or new is None:
            check: Record = {"reason": "missing_before" if old is None else "missing_after"}
        else:
            check = _check_pair(old, new, limits)
            if interpolation == "cubic" and not check["reason"]:
                # Close knots can amplify even tiny position noise in a cubic.
                dt = np.diff(old.t)
                if dt.min() < 0.5 * np.median(dt):
                    check["reason"] = "uneven_reference_clock"
        for j in selected:
            row: Record = {"run": run, "axis": names[j], "index": j, **check}
            if old is not None and new is not None and not check["reason"]:
                row.update(
                    _axis(
                        old,
                        new,
                        j,
                        limits,
                        check["step_s"],
                        interpolation=interpolation,
                        preview=preview,
                    )
                )
            row["status"] = (
                "incomplete" if row["reason"] else "exceeded" if row["exceeded"] else "within"
            )
            rows.append(row)
    counts = Counter(row["status"] for row in rows)
    return {
        "kind": "paired_replay",
        "interpolation": interpolation,
        "schema": 1,
        "status": "exceeded"
        if counts["exceeded"]
        else "incomplete"
        if counts["incomplete"]
        else "within",
        "counts": dict(counts),
        "limits": asdict(limits),
        "runs": len(first.keys() | second.keys()),
        "axes": selected,
        "before_topic": old_topic,
        "after_topic": new_topic,
        "rows": rows,
    }

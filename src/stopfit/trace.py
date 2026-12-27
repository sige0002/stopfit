"""Position logs with explicit units, clock boundaries and optional stop labels."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
XYZ = ("x_m", "y_m", "z_m")


def _label(x: str, name: str) -> str:
    if not isinstance(x, str) or not x.strip() or x.strip() != x:
        raise ValueError(f"invalid {name}")
    if any(ord(c) < 32 for c in x):
        raise ValueError(f"control character in {name}")
    return x


def _finite(x: float, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(float(x)):
        raise ValueError(f"{name} must be a finite number")
    return float(x)


def _array(x: ArrayLike, ndim: int, name: str) -> Vector:
    if not isinstance(x, np.ndarray):
        flat = np.asarray(x, dtype=object).flat
        if any(isinstance(a, (bool, np.bool_)) or not isinstance(a, Real) for a in flat):
            raise ValueError(f"{name} must contain real numbers")
    values = np.asarray(x)
    if values.ndim != ndim or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite {ndim}D numeric array")
    data = np.array(values, dtype=float, copy=True)
    if not np.isfinite(data).all():
        raise ValueError(f"out of range in {name}")
    data.flags.writeable = False
    return data


@dataclass(frozen=True, eq=False, init=False)
class Run:
    """A contiguous recording in seconds. Columns of positions follow Trace.axes.

    Use requests=None for unlabelled data. An empty array means a stop channel
    was recorded but no request occurred.
    """

    name: str
    time_s: Vector
    positions: Vector
    requests: Vector | None
    mode: str
    payload_kg: float | None

    def __init__(
        self,
        name: str,
        time_s: ArrayLike,
        positions: ArrayLike,
        requests: ArrayLike | None = None,
        mode: str = "default",
        payload_kg: float | None = None,
    ):
        t = _array(time_s, 1, "time_s")
        p = _array(positions, 2, "positions")
        if len(t) < 2 or p.shape[0] != len(t) or not p.shape[1]:
            raise ValueError(f"{name} needs at least two times with matching position rows")
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"time_s must strictly increase within run {name}")
        if np.max(np.abs(p)) > 1e8 or np.max(np.abs(t)) > 1e11:
            raise ValueError("check units (seconds, metres and unwrapped radians)")
        if np.min(np.diff(t)) < 1e-9:
            raise ValueError("log resolution is below one nanosecond")
        if payload_kg is not None:
            payload_kg = _finite(payload_kg, "payload_kg")
            if not 0 <= payload_kg <= 1e8:
                raise ValueError("check payload_kg")
        req = None if requests is None else _array(requests, 1, "requests")
        if req is not None and (np.any(np.diff(req) <= 0) or np.any((req < t[0]) | (req > t[-1]))):
            raise ValueError(f"requests must strictly increase inside run {name}")
        object.__setattr__(self, "name", _label(name, "run"))
        object.__setattr__(self, "mode", _label(mode, "mode"))
        object.__setattr__(self, "payload_kg", payload_kg)
        object.__setattr__(self, "positions", p)
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "requests", req)


@dataclass(frozen=True)
class Trace:
    """All runs share joint order, point coordinates, units and label availability."""

    runs: tuple[Run, ...]
    joints: tuple[str, ...] = ()
    has_point: bool = False

    def __post_init__(self):
        object.__setattr__(self, "runs", tuple(self.runs))
        object.__setattr__(self, "joints", tuple(self.joints))
        if not self.runs or any(not isinstance(run, Run) for run in self.runs):
            raise ValueError("expected at least one Run")
        if len(set(run.name for run in self.runs)) != len(self.runs):
            raise ValueError("run names must be unique")
        if not isinstance(self.has_point, bool) or not self.axes:
            raise ValueError("supply joint positions or a 3D point")
        for axis in self.axes:
            _label(axis, "axis")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("duplicate axis names")
        for run in self.runs:
            if run.positions.shape[1] != len(self.axes):
                raise ValueError(f"expected {len(self.axes)} columns in run {run.name}")
            if (run.requests is not None) != self.labelled:
                raise ValueError("mixed label availability")
            if (run.payload_kg is not None) != self.has_payload:
                raise ValueError("mixed payload availability")

    @property
    def axes(self) -> tuple[str, ...]:
        return self.joints + (XYZ if self.has_point else ())

    @property
    def labelled(self) -> bool:
        return self.runs[0].requests is not None

    @property
    def has_payload(self) -> bool:
        return self.runs[0].payload_kg is not None


def _rows(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = tuple(field.strip() for field in next(reader, []))
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError(f"{path.name} needs unique non-empty CSV headers")
        found = False
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path.name} line {reader.line_num} has the wrong width")
            found = True
            yield reader.line_num, dict(zip(header, (s.strip() for s in row), strict=True))
        if not found:
            raise ValueError(f"{path.name} has no data")


def _number(row: dict[str, str], key: str, line: int) -> float:
    if key not in row:
        raise ValueError(f"missing column {key!r}")
    try:
        value = float(row[key])
        if np.isfinite(value):
            return value
    except ValueError:
        pass
    raise ValueError(f"expected a finite number in {key!r} on line {line}")


def _flag(value: str, line: int) -> bool:
    if value.lower() in {"0", "0.0", "false"}:
        return False
    if value.lower() in {"1", "1.0", "true"}:
        return True
    raise ValueError(f"expected 0/1 or false/true in stop on line {line}")


def read_csv(
    path: Path | str,
    *,
    events: Path | str | None = None,
    time: str = "time_s",
    stop: str | None = None,
    joints: Sequence[str] | None = None,
    xyz: Sequence[str] | None = None,
    pauses: bool = False,
) -> Trace:
    """Read joint radians, an XYZ point in metres, or both. See docs/inputs.md."""
    if pauses and events is not None:
        raise ValueError("choose either pauses or events")
    require_stop = stop is not None
    if stop is None:
        stop = "stop"
    marks: dict[str, list[float]] = {}
    if events is not None:
        for i, row in _rows(Path(events)):
            marks.setdefault(row.get("run", "1"), []).append(_number(row, "time_s", i))

    runs: list[Run] = []
    fields: tuple[str, ...] | None = None
    previous: tuple[str, str, float | None] | None = None
    data: list[list[float]] = []
    labels: list[float] = []
    signal = False
    qnames: tuple[str, ...] = ()
    point: tuple[str, ...] = ()
    labelled = False
    channel = False

    def finish(meta: tuple[str, str, float | None]) -> None:
        name, mode, mass = meta
        numbers = np.asarray(data)
        requests = marks.pop(name, []) if events is not None else labels
        runs.append(
            Run(name, numbers[:, 0], numbers[:, 1:], requests if labelled else None, mode, mass)
        )

    for i, row in _rows(Path(path)):
        if fields is None:
            qnames = (
                tuple(c for c in row if c.startswith("q_")) if joints is None else tuple(joints)
            )
            point = tuple(xyz) if xyz is not None else (XYZ if any(c in row for c in XYZ) else ())
            if point and len(point) != 3:
                raise ValueError("xyz needs three coordinate columns")
            if not qnames and not point:
                raise ValueError("expected q_* joint columns or x_m,y_m,z_m")
            fields = (time,) + qnames + point
            if len(set((*fields, stop, "run", "mode", "payload_kg"))) != len(fields) + 4:
                raise ValueError("column roles must be distinct")
            channel = stop in row and not pauses
            if not channel and require_stop and not pauses:
                raise ValueError(f"missing requested stop channel {stop!r}")
            if channel and events is not None:
                raise ValueError("both stop column and events file supplied")
            labelled = channel or events is not None
        name, mode = row.get("run", "1"), row.get("mode", "default")
        mass = _number(row, "payload_kg", i) if "payload_kg" in row else None
        meta = (name, mode, mass)
        if previous is not None and name != previous[0]:
            finish(previous)
            data, labels, signal = [], [], False
        elif previous is not None and meta != previous:
            raise ValueError(f"mode and payload_kg must stay constant in run {name}")
        data.append([_number(row, f, i) for f in fields])
        if channel:
            state = _flag(row[stop], i)
            if state and not signal:
                labels.append(data[-1][0])
            signal = state
        previous = meta

    assert previous is not None
    finish(previous)
    if marks:
        raise ValueError(f"unknown runs in events file: {sorted(marks)[:3]}")
    return Trace(tuple(runs), qnames, bool(point))

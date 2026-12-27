"""Causal entry-state estimation and interval-based rest measurements."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

from .trace import Run, Trace, Vector, _finite

# Secants subtract nearby positions and times. Keep exact threshold speeds
# stable when decimal observations round to binary floating point.
LEVEL_EPS = 1e-10


@dataclass(frozen=True)
class Settings:
    """Sampling and rest definitions, expressed in SI units."""

    joint_tol: float = 0.02
    point_tol: float = 0.005
    dwell_s: float = 0.100
    history_s: float = 0.065
    horizon_s: float = 1.0
    gap_s: float = 0.055
    lookback_s: float = 0.4

    def __post_init__(self):
        for field in fields(self):
            x = _finite(getattr(self, field.name), field.name)
            if not 1e-8 <= x <= 1e6:
                raise ValueError(f"{field.name} must be positive and in SI units")
        if self.dwell_s >= self.horizon_s:
            raise ValueError("horizon_s must exceed dwell_s")


@dataclass(frozen=True, eq=False)
class State:
    """Uses only observations at or before the reference time."""

    run: Run
    index: int
    velocity: Vector
    n_joints: int

    @property
    def position(self) -> Vector:
        return self.run.positions[self.index]

    @property
    def joint_speed(self) -> float:
        return float(np.max(np.abs(self.velocity[: self.n_joints]), initial=0.0))

    @property
    def point_speed(self) -> float:
        return float(np.linalg.norm(self.velocity[self.n_joints :]))

    def speeds(self) -> dict[str, float]:
        data = {}
        if self.n_joints:
            data["speed_rad_s"] = self.joint_speed
        if self.n_joints < len(self.velocity):
            data["speed_m_s"] = self.point_speed
        return data


@dataclass(frozen=True)
class Profile:
    """Approximate first-order stop signature for simple, well-resolved curves."""

    status: str
    lag_ms: float | None = None
    deceleration: float | None = None
    relative_rmse: float | None = None


@dataclass(frozen=True, eq=False)
class Event:
    run: Run
    kind: str
    time_s: float
    status: str
    state: State | None = None
    rest_ms: float | None = None
    confirmed_ms: float | None = None
    drop10_ms: float | None = None
    peak_rad: float | None = None
    final_rad: float | None = None
    peak_mm: float | None = None
    final_mm: float | None = None
    path_mm: float | None = None
    axis_peaks: tuple[float, ...] = ()
    profile: Profile | None = None
    resumed: bool | None = None

    def targets(self) -> dict[str, float]:
        return {
            key: float(value)
            for key, value in (
                ("rest_ms", self.rest_ms),
                ("peak_rad", self.peak_rad),
                ("peak_mm", self.peak_mm),
            )
            if value is not None
        }

    def record(self, trace: Trace) -> dict:
        row = dict(
            run=self.run.name,
            mode=self.run.mode,
            payload_kg=self.run.payload_kg,
            kind=self.kind,
            time_s=self.time_s,
            status=self.status,
            rest_ms=self.rest_ms,
            confirmed_ms=self.confirmed_ms,
            drop10_ms=self.drop10_ms,
            resumed=self.resumed,
        )
        if self.state is not None:
            row.update(self.state.speeds())
        if trace.joints:
            row.update(peak_rad=self.peak_rad, final_rad=self.final_rad)
            row.update(
                {
                    f"peak_rad.{key}": value
                    for key, value in zip(trace.joints, self.axis_peaks, strict=False)
                }
            )
        if trace.has_point:
            row.update(peak_mm=self.peak_mm, final_mm=self.final_mm, path_mm=self.path_mm)
        if self.profile is not None:
            units = "rad_s2" if trace.joints else "m_s2"
            row.update(
                fit=self.profile.status,
                lag_ms=self.profile.lag_ms,
                fit_relative_rmse=self.profile.relative_rmse,
            )
            row[f"decel_{units}"] = self.profile.deceleration
        return row


@dataclass(frozen=True, eq=False)
class Analysis:
    trace: Trace
    settings: Settings
    events: tuple[Event, ...]
    gaps: int

    @property
    def measured(self) -> tuple[Event, ...]:
        return tuple(e for e in self.events if e.status == "measured")


def _signature(t: Vector, p: Vector, velocity: Vector, n: int) -> Profile:
    """Fit a coasting interval and one deceleration ramp to interval velocities.

    Include the first quiet interval. A shared scalar multiplies the full entry
    velocity, so curves that turn or overshoot cannot hide in a scalar projection.
    """
    if len(t) < 9 or t[-2] <= 0:
        return Profile("too_few_samples")
    v = velocity[:n] if n else velocity
    initial = float(np.max(np.abs(v))) if n else float(np.linalg.norm(v))
    if initial < 1e-10:
        return Profile("no_entry_motion")
    gap = np.diff(t)
    h = float(gap.max())
    obs = (np.diff(p[:, : len(v)], axis=0) / gap[:, None]) / initial
    direction = v / initial
    square = float(direction @ direction)
    component = (obs @ direction) / square
    weights = gap / t[-1]
    orthogonal = float(weights @ np.sum((obs - component[:, None] * direction) ** 2, axis=1))
    lower = max(t[-2] * 0.75, t[-2] - h)
    upper = t[-2] + 2.0 * h
    left, right = 0.0, t[-2]
    # Two progressively finer grids avoid initial guesses and large dependencies.
    for _ in range(2):
        stops, starts = np.meshgrid(np.linspace(lower, upper, 13), np.linspace(left, right, 31))
        candidates = stops > starts + 0.5 * h
        a, b = starts[candidates, None], stops[candidates, None]
        if not len(b):
            return Profile("too_few_samples")
        if len(t) > 5000:
            return Profile("long_record")
        distance = t - (np.maximum(t - a, 0.0) ** 2 - np.maximum(t - b, 0.0) ** 2) / (2 * (b - a))
        predicted = np.diff(distance, axis=1) / gap
        e = ((predicted - component) ** 2) @ weights + orthogonal / square
        i = int(np.argmin(e))
        err = math.sqrt(float(e[i]))
        lag, end = float(a[i, 0]), float(b[i, 0])
        dl, de = (right - left) / 30, (upper - lower) / 12
        lower, upper = max(0.0, end - de), end + de
        left, right = max(0.0, lag - dl), lag + dl
    if err > 0.08:
        return Profile("poor_fit", relative_rmse=err)
    if end - lag < 4.0 * h:
        return Profile("short_ramp", relative_rmse=err)
    if lag < h:
        return Profile("lag_below_resolution", relative_rmse=err)
    return Profile("fitted", 1000 * lag, initial / (end - lag), err)


def _spans(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Return half-open ranges of True intervals."""
    edges = np.nonzero(np.diff(np.r_[False, mask, False]))[0]
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


class Motion:
    """Per-run interval velocities, quiet segments and trailing speed estimates."""

    def __init__(self, run: Run, trace: Trace, settings: Settings):
        self.run = run
        self.t = run.time_s
        self.p = run.positions
        self.n = len(trace.joints)
        self.settings = settings
        self.eps = max(1e-12, 2.0 * float(np.spacing(np.abs(self.t).max())))
        dt = np.diff(self.t)
        self.bad = dt > settings.gap_s + self.eps
        velocity = np.diff(self.p, axis=0) / dt[:, None]
        self.levels = np.maximum(
            np.max(np.abs(velocity[:, : self.n]), axis=1, initial=0.0) / settings.joint_tol,
            np.linalg.norm(velocity[:, self.n :], axis=1) / settings.point_tol,
        )
        self.quiet = (self.levels <= 1.0 + LEVEL_EPS) & ~self.bad
        self.rests = [
            (a, b)
            for a, b in _spans(self.quiet)
            if b - a >= 3 and self.t[b] - self.t[a] >= settings.dwell_s - self.eps
        ]

    def entry(self, k: int) -> tuple[State | None, str]:
        """OLS velocity on a trailing window ending at sample k. No look-ahead."""
        start = min(
            k - 2, int(np.searchsorted(self.t, self.t[k] - self.settings.history_s - self.eps))
        )
        if start < 0 or self.t[k] - self.t[start] < self.settings.history_s * 0.5 - self.eps:
            return None, "short_history"
        if self.bad[start:k].any():
            return None, "history_gap"
        dt = self.t[start : k + 1] - self.t[k]
        x = dt - np.mean(dt)
        velocity = (x @ (self.p[start : k + 1] - self.p[k])) / (x @ x)
        state = State(self.run, k, velocity, self.n)
        # A trailing fit alone can look like motion after a recorded pause.
        if self.quiet[k - 1] or self.level(state) < 3.0 - LEVEL_EPS:
            return state, "weak_entry"
        return state, "moving"

    def level(self, state: State) -> float:
        return max(
            state.joint_speed / self.settings.joint_tol, state.point_speed / self.settings.point_tol
        )

    def request(self, t0: float, until: float = math.inf) -> Event:
        t = self.t
        k = int(np.searchsorted(t, t0, side="right")) - 1
        state, code = self.entry(k)

        def reject(why: str) -> Event:
            return Event(self.run, "request", t0, why, state)

        if state is None or code != "moving":
            return reject(code)
        end = min(t0 + self.settings.horizon_s, until, t[-1])
        limit = min(
            int(np.searchsorted(t, end + self.eps, side="right")),
            int(np.searchsorted(t, until, side="left")),
        )
        # Intervals k..limit-2 are fully observed after including the request sample.
        if limit < k + 2:
            return reject("overlap" if until <= end else "truncated")
        gaps = np.flatnonzero(self.bad[k : limit - 1])
        stop = k + int(gaps[0]) + 1 if gaps.size else limit
        for left, right in _spans(self.quiet[k : stop - 1]):
            a, b = k + left, k + right
            if b - a < 3 or t[b] - max(t[a], t0) < self.settings.dwell_s - self.eps:
                continue
            if a == k:
                return reject("motion_unresolved")
            return self.measured("request", t0, state, a, stop)
        if gaps.size:
            return reject("sample_gap")
        if until <= end:
            return reject("overlap")
        if t[-1] + self.eps < t0 + self.settings.horizon_s:
            return reject("truncated")
        return reject("no_rest")

    def measured(self, kind: str, t0: float, state: State, a: int, limit: int) -> Event:
        k, t, p = state.index, self.t, self.p
        b = max(a + 3, int(np.searchsorted(t, t[a] + self.settings.dwell_s - self.eps)))
        fraction = (t0 - t[k]) / (t[k + 1] - t[k])
        start = p[k] + fraction * (p[k + 1] - p[k])
        delta = p[k + 1 : b + 1] - start
        peak_rad = final_rad = peak_mm = final_mm = path_mm = None
        per_axis: tuple[float, ...] = ()
        if self.n:
            joint = np.abs(delta[:, : self.n])
            peak_rad, final_rad = float(np.max(joint)), float(np.max(joint[-1]))
            per_axis = tuple(joint.max(axis=0).tolist())
        if self.n < p.shape[1]:
            point = delta[:, self.n :] * 1000
            distances = np.linalg.norm(point, axis=1)
            path_mm = float(
                np.linalg.norm(np.diff(point, axis=0, prepend=np.zeros((1, 3))), axis=1).sum()
            )
            peak_mm, final_mm = float(np.max(distances)), float(distances[-1])
        crossing = np.flatnonzero(self.levels[k:b] <= 0.9 * self.level(state))
        drop = None
        if len(crossing):
            i = k + int(crossing[0])
            drop = float((t[i + 1] - t0) * 1000)
        signature = None
        if kind == "request":
            signature = _signature(
                np.r_[0, t[k + 1 : a + 2] - t0],
                np.vstack([start, p[k + 1 : a + 2]]),
                state.velocity,
                self.n,
            )
        return Event(
            self.run,
            kind,
            t0,
            "measured",
            state,
            rest_ms=float((t[a] - t0) * 1000),
            confirmed_ms=float((t[b] - t0) * 1000),
            drop10_ms=drop,
            peak_rad=peak_rad,
            final_rad=final_rad,
            peak_mm=peak_mm,
            final_mm=final_mm,
            path_mm=path_mm,
            axis_peaks=per_axis,
            profile=signature,
            resumed=bool(np.any(self.levels[b : limit - 1] > 1.0 + LEVEL_EPS)),
        )

    def pauses(self) -> list[Event]:
        """Use the latest peak trailing speed in the uninterrupted pre-pause window."""
        events = []
        previous = 0
        for a, b in self.rests:
            left = max(previous, int(np.searchsorted(self.t, self.t[a] - self.settings.lookback_s)))
            previous = b
            gaps = np.flatnonzero(self.bad[left:a])
            if len(gaps):
                left += int(gaps[-1]) + 1
            best = None
            for k in range(left, a):
                state, code = self.entry(k)
                if (
                    state is not None
                    and code == "moving"
                    and (best is None or self.level(state) >= self.level(best) * (1.0 - 1e-10))
                ):
                    best = state
            if best is not None:
                t0 = float(self.t[best.index])
                limit = b + 1
                # A maximal quiet span ends at sample b. The next interval
                # witnesses a restart only if observable before a gap or cutoff.
                if (
                    b < len(self.bad)
                    and not self.bad[b]
                    and self.t[b + 1] <= t0 + self.settings.horizon_s + self.eps
                ):
                    limit += 1
                events.append(self.measured("pause", t0, best, a, limit))
        return events


def analyze(trace: Trace, settings: Settings = Settings()) -> Analysis:
    """Retain every stop request, including incomplete and unsupported observations."""
    events: list[Event] = []
    gaps = 0
    for run in trace.runs:
        motion = Motion(run, trace, settings)
        gaps += int(motion.bad.sum())
        if run.requests is None:
            events.extend(motion.pauses())
        else:
            for i, time in enumerate(run.requests):
                upcoming = float(run.requests[i + 1]) if i + 1 < len(run.requests) else math.inf
                events.append(motion.request(float(time), upcoming))
    return Analysis(trace, settings, tuple(events), gaps)

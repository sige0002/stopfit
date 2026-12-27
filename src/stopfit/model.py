"""Empirical response curves and whole-run calibration for labelled requests."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

import numpy as np

from .measure import Analysis, Event, Motion, Settings, State
from .trace import Trace, Vector, _finite

MIN_TRAIN_RUNS = 12
MIN_TRAIN_EVENTS = 16
PENALTIES = (0.001, 0.1, 1.0, 10.0, 100.0)


def _rank(n: int, coverage: float) -> int:
    # Treat the user's decimal value as the intended coverage at exact boundaries.
    return int((Decimal(str(coverage)) * (n + 1)).to_integral_value(rounding=ROUND_CEILING))


def _targets(event: Event) -> Vector:
    return np.asarray(list(event.targets().values()), dtype=float)


def _design(state: State, settings: Settings) -> tuple[Vector, Vector]:
    """Keep speed in its own feature block so that drift and braking can differ."""
    speeds = np.array(list(state.speeds().values()))
    n = state.n_joints
    direction = np.r_[
        state.velocity[:n] / max(state.joint_speed, settings.joint_tol),
        state.velocity[n:] / max(state.point_speed, settings.point_tol),
    ]
    return speeds, np.r_[state.position, direction, state.run.payload_kg or 0.0]


def _predictors(speed: Vector, context: Vector) -> Vector:
    motion = np.c_[speed, speed**2]
    changes = (motion[:, :, None] * context[:, None, :]).reshape(len(speed), -1)
    return np.c_[motion, context, changes]


def _solve(x: Vector, y: Vector, penalty: float) -> tuple[Vector, Vector]:
    xm, ym = np.mean(x, axis=0), np.mean(y, axis=0)
    x = x - xm
    y = y - ym
    if x.shape[1] < len(x):
        coef = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
    else:
        coef = x.T @ np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), y)
    return coef, ym - xm @ coef


def _curve(x: Vector, y: Vector, groups: Vector) -> tuple[Vector, Vector, Vector]:
    """Tune regularization separately for each response, grouping by run."""
    losses = np.zeros((len(PENALTIES), y.shape[1]))
    models = []
    for i, penalty in enumerate(PENALTIES):
        for fold in range(4):
            mask = groups % 4 == fold
            coef, bias = _solve(x[~mask], y[~mask], penalty)
            losses[i] += np.sum(np.abs(x[mask] @ coef + bias - y[mask]), axis=0)
        models.append(_solve(x, y, penalty))
    choices = np.argmin(losses, axis=0)
    coef = np.column_stack([models[i][0][:, j] for j, i in enumerate(choices)])
    bias = np.asarray([models[i][1][j] for j, i in enumerate(choices)])
    return coef, bias, np.asarray(PENALTIES)[choices]


@dataclass(frozen=True)
class Match:
    status: str
    distance: float | None = None
    nearest: Event | None = None
    estimate: Vector | None = None
    scale: Vector | None = None


class Curve:
    """One model per stop mode. All data-selected thresholds use fitting runs only."""

    def __init__(self, train: list[Event], settings: Settings):
        self.settings = settings
        self.train = tuple(train)
        self.targets = tuple(train[0].targets())
        groups = {key: i for i, key in enumerate(dict.fromkeys(e.run.name for e in train))}
        indices = np.array([groups[e.run.name] for e in train])
        states = [e.state for e in train if e.state is not None]
        speed, context = map(np.stack, zip(*[_design(s, settings) for s in states], strict=True))
        n = states[0].n_joints
        d = len(states[0].velocity)
        self.mass = states[0].run.payload_kg is not None
        self.speed_min, self.speed_max = speed.min(axis=0), speed.max(axis=0)
        self.low, self.high = context.min(axis=0), context.max(axis=0)
        self.position_tol = np.r_[np.full(n, 0.01), np.full(d - n, 0.002)]
        self.min_range = np.r_[np.full(n, 0.10), np.full(d - n, 0.02), np.ones(d), 0.1]
        self.context_range = np.maximum(self.high - self.low, self.min_range)
        self.center = (self.high + self.low) * 0.5
        self.speed_scale = np.maximum(self.speed_max, list(_speed_tolerances(states[0], settings)))
        self.speeds = speed / self.speed_scale
        self.contexts = (context - self.center) / self.context_range
        self.directions = context[:, d : 2 * d]
        x = _predictors(self.speeds, self.contexts)
        y = np.stack([_targets(e) for e in train])
        self.floor = np.maximum(0.25 * np.median(y, axis=0), 1e-9)
        self.coef, self.bias, self.penalties = _curve(x, y, indices)

    def match(self, state: State) -> Match:
        """Gate on component ranges plus joint support in speed, direction and pose."""
        if (state.run.payload_kg is not None) != self.mass:
            return Match("payload_missing_or_unexpected")
        speed, context = _design(state, self.settings)
        if context[-1] < self.low[-1] - 1e-10 or context[-1] > self.high[-1] + 1e-10:
            return Match("payload_range")
        n, d = state.n_joints, len(state.velocity)
        if np.any(speed < self.speed_min - 1e-10) or np.any(speed > self.speed_max + 1e-10):
            return Match("speed_range")
        if np.any(context[:d] < self.low[:d] - self.position_tol) or np.any(
            context[:d] > self.high[:d] + self.position_tol
        ):
            return Match("pose_range")
        # An exact componentwise match is unnecessary, but at least one *same*
        # reference must agree in direction, context and speed simultaneously.
        compatible = np.ones(len(self.train), dtype=bool)
        for a, b in ((0, n), (n, d)):
            if a == b:
                continue
            v = context[d + a : d + b]
            refs = self.directions[:, a:b]
            norm = np.linalg.norm(v)
            if norm >= 0.5:
                products = np.linalg.norm(refs, axis=1) * norm
                compatible &= (products > 1e-12) & (refs @ v >= 0.8 * products)
        if not np.any(compatible):
            return Match("direction")
        s = speed / self.speed_scale
        z = (context - self.center) / self.context_range
        distances = np.maximum(
            np.max(np.abs(self.speeds - s), axis=1),
            np.max(np.abs(self.contexts - z), axis=1),
        )
        distances[~compatible] = np.inf
        idx = int(np.argmin(distances))
        gap = float(distances[idx])
        if gap > 0.40:
            return Match("sparse", gap, self.train[idx])
        pred = _predictors(s[None], z[None])[0] @ self.coef + self.bias
        if not np.isfinite(pred).all() or pred[0] <= 0 or np.any(pred < -1e-9):
            return Match("invalid_curve", gap, self.train[idx])
        return Match(
            "estimated", gap, self.train[idx], np.maximum(pred, 0.0), np.maximum(self.floor, pred)
        )


def _speed_tolerances(state: State, settings: Settings):
    if state.n_joints:
        yield settings.joint_tol
    if len(state.velocity) > state.n_joints:
        yield settings.point_tol


@dataclass(frozen=True)
class Profile:
    mode: str
    status: str
    coverage: float
    fit_runs: int = 0
    calibration_runs: int = 0
    supported_runs: int = 0
    calibration_events: int = 0
    supported_events: int = 0
    multiplier: float | None = None
    curve: Curve | None = None

    def describe(self) -> dict:
        return dict(
            mode=self.mode,
            status=self.status,
            coverage=self.coverage,
            fit_runs=self.fit_runs,
            calibration_runs=self.calibration_runs,
            supported_runs=self.supported_runs,
            calibration_events=self.calibration_events,
            supported_events=self.supported_events,
            multiplier=self.multiplier,
            penalties=None if self.curve is None else self.curve.penalties.tolist(),
        )


@dataclass(frozen=True)
class Model:
    """Profiles for one trace schema and one set of measurement definitions."""

    joints: tuple[str, ...]
    has_point: bool
    settings: Settings
    profiles: dict[str, Profile]


def _fit_mode(events: list[Event], mode: str, settings: Settings, coverage: float) -> Profile:
    if not events:
        return Profile(mode, "no_requests", coverage)
    if any(e.status != "measured" for e in events):
        return Profile(mode, "unresolved_requests", coverage)
    runs = list(dict.fromkeys(e.run.name for e in events))
    minimum_cal = (
        int((Decimal(1) / (1 - Decimal(str(coverage)))).to_integral_value(rounding=ROUND_CEILING))
        - 1
    )
    split = min(2 * len(runs) // 3, len(runs) - minimum_cal)
    if split < MIN_TRAIN_RUNS:
        return Profile(mode, "too_few_runs", coverage)
    train_runs = set(runs[:split])
    train = [e for e in events if e.run.name in train_runs]
    if len(train) < MIN_TRAIN_EVENTS:
        return Profile(mode, "too_few_events", coverage)
    curve = Curve(train, settings)
    scores: dict[str, float] = {}
    supported = 0
    for e in events:
        if e.run.name in train_runs:
            continue
        assert e.state is not None
        match = curve.match(e.state)
        if match.estimate is None or match.scale is None:
            continue
        residual = float(np.max(np.abs(_targets(e) - match.estimate) / match.scale))
        scores[e.run.name] = max(residual, scores.get(e.run.name, 0.0))
        supported += 1
    rank = _rank(len(scores), coverage)
    multiplier = None if rank > len(scores) else sorted(scores.values())[rank - 1]
    return Profile(
        mode,
        "ready" if multiplier is not None else "insufficient_support",
        coverage,
        split,
        len(runs) - split,
        len(scores),
        len(events) - len(train),
        supported,
        multiplier,
        curve if multiplier is not None else None,
    )


def fit(analysis: Analysis, coverage: float = 0.90) -> Model:
    """Partition labelled requests by stop mode. Failed fits carry a status."""
    coverage = _finite(coverage, "coverage")
    if not 0.5 <= coverage <= 0.999:
        raise ValueError("coverage must be in [0.5, 0.999]")
    if not analysis.trace.labelled:
        raise ValueError("natural pauses cannot train a stop model. Supply recorded request times.")
    modes = dict.fromkeys(run.mode for run in analysis.trace.runs)
    profiles = {
        mode: _fit_mode(
            [e for e in analysis.events if e.run.mode == mode], mode, analysis.settings, coverage
        )
        for mode in modes
    }
    return Model(analysis.trace.joints, analysis.trace.has_point, analysis.settings, profiles)


def _row(model: Model, motion: Motion, k: int) -> dict:
    run = motion.run
    row = dict(run=run.name, time_s=float(run.time_s[k]), mode=run.mode, payload_kg=run.payload_kg)
    state, status = motion.entry(k)
    if state is not None:
        row.update(state.speeds())
    if state is None or status != "moving":
        return dict(**row, status=status)
    profile = model.profiles.get(run.mode)
    if profile is None:
        return dict(**row, status="unknown_mode")
    if profile.curve is None or profile.multiplier is None:
        return dict(**row, status=profile.status)
    match = profile.curve.match(state)
    row["status"] = match.status
    if match.nearest is not None:
        row.update(
            nearest_run=match.nearest.run.name,
            nearest_time_s=match.nearest.time_s,
            distance=match.distance,
        )
    if match.estimate is not None and match.scale is not None:
        span = profile.multiplier * match.scale
        for i, name in enumerate(profile.curve.targets):
            row[name] = float(match.estimate[i])
            row[f"{name}_low"] = max(0.0, float(match.estimate[i] - span[i]))
            row[f"{name}_high"] = float(match.estimate[i] + span[i])
    return row


def scan(model: Model, trace: Trace, stride: int = 1) -> list[dict]:
    """Counterfactual replay over sampled states. Each row includes support status."""
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    if trace.joints != model.joints or trace.has_point != model.has_point:
        raise ValueError("joint names, column order and point availability must match reference")
    rows: list[dict] = []
    for run in trace.runs:
        motion = Motion(run, trace, model.settings)
        rows.extend(_row(model, motion, k) for k in range(0, len(run.time_s), stride))
    return rows

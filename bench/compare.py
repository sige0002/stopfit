"""Predict the observed response of a held-out, jerk-limited two-axis simulator.

Ruckig generates the recordings and supplies no information at fit time.
The benchmark compares regressors. It does not rank trajectory generators.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import ruckig as rk
import scipy
import sklearn
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import stopfit as sf

STEP = 0.004
REQUEST = 0.16
SEEDS = (3217, 8511, 12033)
TARGETS = ("rest_ms", "peak_rad", "peak_mm")
AXES = ("q_shoulder", "q_elbow")
FEATURES = ("speed_rad_s", "speed_m_s")
PAYLOADS = (0.0, 0.5, 1.0)


def point(q: np.ndarray) -> np.ndarray:
    angle = q[:, 0] + q[:, 1]
    x = 0.31 * np.cos(q[:, 0]) + 0.25 * np.cos(angle)
    y = 0.31 * np.sin(q[:, 0]) + 0.25 * np.sin(angle)
    return np.column_stack([x, y, np.zeros(len(q))])


def motion(rng, idx: str, extra_lag: float = 0.0, high: float = 1.58) -> sf.Run:
    q = rng.uniform([-0.9, 0.55], [0.9, 1.35])
    v = rng.uniform(0.32, high) * np.array([1.0, rng.uniform(-0.68, -0.22)])
    load = float(rng.choice(PAYLOADS))
    # These hidden parameters define the simulation, never the fits.
    delay = rng.uniform(0.025, 0.045) + extra_lag
    limit = 9.5 / (1.20 + load * 0.75 + 0.40 * np.sin(q[0]) + 0.25 * np.cos(q[1]))
    jerk = (82.0 + 12 * np.cos(q[0])) / (1 + load * 0.4)
    params = rk.InputParameter(2)
    params.control_interface = rk.ControlInterface.Velocity
    params.synchronization = rk.Synchronization.Time
    params.current_position = (q + v * delay).tolist()
    params.current_velocity = v.tolist()
    params.target_velocity = params.target_acceleration = [0.0, 0.0]
    params.max_acceleration = [limit, 1.3 * limit]
    params.max_jerk = [jerk, 1.3 * jerk]
    path = rk.Trajectory(2)
    if rk.Ruckig(2, STEP).calculate(params, path) != rk.Result.Working:
        raise RuntimeError("trajectory generation failed")
    t = np.arange(251) * STEP
    pos = q + np.outer(t - REQUEST, v)
    for j in np.flatnonzero(t > REQUEST + delay):
        pos[j] = path.at_time(min(path.duration, t[j] - REQUEST - delay))[0]
    return sf.Run(f"sim-{idx}", t, np.c_[pos, point(pos)], [REQUEST], payload_kg=load)


def trials(seed: int, count: int, extra_lag: float = 0.0, high: float = 1.58) -> sf.Analysis:
    rng = np.random.default_rng(seed)
    runs = tuple(motion(rng, f"{seed}-{i}", extra_lag, high) for i in range(count))
    result = sf.analyze(sf.Trace(runs, AXES, True))
    if len(result.measured) != count:
        raise RuntimeError("unresolved reference requests")
    return result


def inputs(events):
    # Each baseline receives the same logged state, including measured load.
    return np.stack(
        [
            np.r_[
                e.state.position,
                e.state.velocity,
                [e.state.speeds()[f] for f in FEATURES],
                e.run.payload_kg,
            ]
            for e in events
        ]
    )


def targets(events):
    return np.array([[e.targets()[name] for name in TARGETS] for e in events])


def physics(x, y, query, *, jerk: bool, by_payload: bool):
    """Fit one lag and acceleration (and optionally jerk) with exact arm kinematics."""

    def predict(states, p):
        v = states[:, -3]
        duration = v / p[1]
        if jerk:
            duration = np.where(
                v <= p[1] ** 2 / p[2], 2 * np.sqrt(v / p[2]), duration + p[1] / p[2]
            )
        distance = v * (p[0] + duration / 2)
        after = states[:, :2] + states[:, 5:7] * (distance / v)[:, None]
        excursion = np.linalg.norm(point(after) - states[:, 2:5], axis=1)
        return np.c_[1000 * (p[0] + duration), distance, 1000 * excursion]

    result = np.zeros((len(query), 3))
    for mass in PAYLOADS if by_payload else (None,):
        mask = x[:, -1] == mass if mass is not None else np.ones(len(x), dtype=bool)
        where = query[:, -1] == mass if mass is not None else np.ones(len(query), dtype=bool)
        count = 3 if jerk else 2
        fit = least_squares(
            lambda p, m=mask: ((predict(x[m], p) - y[m]) / np.median(y[m], axis=0)).ravel(),
            [0.03, 6.0, 75.0][:count],
            bounds=([0.0, 0.1, 1.0][:count], [0.6, 100.0, 5000.0][:count]),
            loss="soft_l1",
            f_scale=0.05,
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        result[where] = predict(query[where], fit.x)
    return result


def estimates(train, selected, matches, seed):
    x, y = inputs(train), targets(train)
    query = inputs(selected)
    for name, jerk, payload in [
        ("constant deceleration", False, False),
        ("payload + constant deceleration", False, True),
        ("payload + jerk", True, True),
    ]:
        yield name, physics(x, y, query, jerk=jerk, by_payload=payload)
    poly = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(2, include_bias=False),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-4, 4, 17), alpha_per_target=True),
    )
    yield "sklearn polynomial ridge", poly.fit(x, y).predict(query)
    trees = ExtraTreesRegressor(n_estimators=128, random_state=seed, n_jobs=1)
    scale = np.median(y, axis=0)
    yield "sklearn extra trees", trees.fit(x, y / scale).predict(query) * scale
    yield "stopfit", np.stack([m.estimate for m in matches])


def compare(seed, errors, covered, shifted):
    reference = trials(seed, 360)
    profile = sf.fit(reference).profiles["default"]
    curve = profile.curve
    assert profile.status == "ready" and curve is not None and len(curve.train) == 240
    held = trials(seed + 1, 240)
    changed = trials(seed + 1, 240, 0.080)
    calibration = reference.events[240:]
    mask = [i for i, e in enumerate(calibration) if curve.match(e.state).estimate is not None]
    cal = [calibration[i] for i in mask]
    test, drift, rejected = [], [], Counter()
    for reference_event, changed_event in zip(held.events, changed.events, strict=True):
        match = curve.match(reference_event.state)
        if match.estimate is None:
            rejected[match.status] += 1
        else:
            # The extra delay is undetectable from the entry state.
            drift.append(changed_event)
            test.append(reference_event)
    use = cal + test
    values = targets(use)
    floor = np.median(targets(curve.train), axis=0) * 0.25
    for name, pred in estimates(curve.train, use, [curve.match(e.state) for e in use], seed):
        scale = np.maximum(pred, floor)
        absolute = np.abs(pred - values)
        calibration_scores = np.max(absolute[: len(cal)] / scale[: len(cal)], axis=1)
        multiplier = np.sort(calibration_scores)[math.ceil((len(cal) + 1) * 0.90) - 1]
        if name == "stopfit":
            np.testing.assert_allclose(multiplier, profile.multiplier)
        width = multiplier * scale[len(cal) :]
        eligible = absolute[len(cal) :]
        errors.setdefault(name, []).append(eligible)
        covered.setdefault(name, []).append(np.all(eligible <= width, axis=1))
        changed_error = np.abs(pred[len(cal) :] - targets(drift))
        shifted.setdefault(name, []).append(np.all(changed_error <= width, axis=1))
    # A change in entry speeds can conceal a response-time regression in the raw median.
    checks = {}
    for key, batch in (
        ("reference", None),
        ("unchanged", held),
        ("hidden_80ms", changed),
        ("slower", trials(seed + 2, 240, high=1.0)),
        ("slower_plus_35ms", trials(seed + 2, 240, extra_lag=0.035, high=1.0)),
    ):
        if key == "reference":
            checks[key] = dict(median_ms=round(float(np.median(targets(cal)[:, 0])), 3))
            continue
        _, check = sf.compare(reference, batch)
        detail = check.modes[0]
        checks[key] = dict(
            result=detail["status"],
            used=detail["compared"],
            p_value=detail["p_value"],
            median_ms=round(
                float(np.median([r["rest_ms"] for r in check.rows if r["status"] == "compared"])), 3
            ),
            trial_larger=round(detail["trial_larger"], 5),
        )
    return dict(
        checks=checks,
        seed=seed,
        train=240,
        calibration=120,
        used_calibration=len(cal),
        held=240,
        estimated=len(test),
        abstained=dict(rejected),
    )


def run():
    errors, covered, shifted = {}, {}, {}
    cohorts = [compare(seed, errors, covered, shifted) for seed in SEEDS]
    scores = {}
    for name, values in errors.items():
        all_errors = np.vstack(values)
        scores[name] = {
            "mae": dict(zip(TARGETS, np.mean(all_errors, axis=0).round(6).tolist(), strict=True)),
            "p95": dict(
                zip(TARGETS, np.quantile(all_errors, 0.95, axis=0).round(6).tolist(), strict=True)
            ),
            "coverage": round(float(np.concatenate(covered[name]).mean()), 5),
            "drift_coverage": round(float(np.concatenate(shifted[name]).mean()), 5),
        }
    return dict(
        versions=dict(
            ruckig=rk.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
        ),
        cohorts=cohorts,
        scores=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    text = json.dumps(run(), indent=2, allow_nan=False)
    if opts.out is not None:
        with opts.out.open("x", encoding="utf-8") as file:
            print(text, file=file)
    print(text)

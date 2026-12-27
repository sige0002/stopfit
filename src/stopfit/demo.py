"""Repeatable two-link example. All positions and stop requests are synthetic."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .trace import Vector


def _write(writer, name: str, t: Vector, q: Vector, payload: float, request: int | None):
    shoulder, elbow = q.T
    x = 0.34 * np.cos(shoulder) + 0.27 * np.cos(shoulder + elbow)
    y = 0.34 * np.sin(shoulder) + 0.27 * np.sin(shoulder + elbow)
    for k, t0 in enumerate(t):
        row = [name, f"{t0:.6f}", "cancel", payload]
        if request is not None:
            row.append(int(k == request))
        writer.writerow([*row, *[f"{v:.10f}" for v in (*q[k], x[k], y[k], 0.0)]])


def generate(directory: Path) -> tuple[Path, Path]:
    """Write an explicitly labelled reference and a new, unlabelled path."""
    reference, query = directory / "stops.csv", directory / "path.csv"
    meta = ["run", "time_s", "mode", "payload_kg"]
    axes = ["q_shoulder", "q_elbow", "x_m", "y_m", "z_m"]
    rng = np.random.default_rng(1988)

    def stops(path: Path, name: str, count: int, added_s: float):
        with path.open("x", newline="", encoding="utf-8") as source:
            writer = csv.writer(source)
            writer.writerow([*meta, "stop", *axes])
            t = np.asarray(np.arange(221 if added_s else 181) * 0.005, dtype=np.float64)
            u = t - 0.20
            for k in range(count):
                speed = rng.uniform(0.25, 1.65)
                mass = float(rng.choice([0.2, 0.65, 1.1]))
                lag = rng.uniform(0.028, 0.058) + added_s
                pose = np.array([rng.uniform(-0.80, 0.80), rng.uniform(0.50, 1.35)])
                direction = np.array([1.0, rng.uniform(-0.66, -0.18)])
                brake = 7.5 / (1 + mass * 0.8 + pose[0] * 0.25)
                ramp = speed / brake
                displacement = speed * u - 0.5 * brake * (
                    np.maximum(u - lag, 0) ** 2 - np.maximum(u - lag - ramp, 0) ** 2
                )
                q = pose + np.outer(displacement, direction)
                _write(writer, f"{name}-{k + 1:03}", t, q, mass, 40)

    stops(reference, "log", 120, 0.0)
    stops(directory / "later.csv", "trial", 48, 0.080)
    with query.open("x", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow([*meta, *axes])
        t = np.asarray(np.arange(181) * 0.005, dtype=np.float64)
        speed = 0.36 + 1.54 * np.sin(np.pi * t / 0.9) ** 4
        q = np.array([-0.46, 1.16]) + np.outer(np.cumsum(speed * 0.005), [1.0, -0.42])
        _write(writer, "pick-01", t, q, 0.65, None)
    return reference, query

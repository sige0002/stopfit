"""Independent rigid-body log generator and chronological evaluation.

The simulated plant knows its actuators. Stopfit sees only positions, optional
payload labels, run IDs and the request times. No control process is started.
"""

from __future__ import annotations

from collections import Counter

import mujoco as mj
import numpy as np
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor

from stopfit import Run, Trace, analyze, fit, scan

DT = 0.002
STRIDE = 2
PRE = 50
SAMPLE = PRE // STRIDE
TRAIN = 360
TEST = 180
JOINTS = ("waist", "shoulder", "elbow")
XML = """
<mujoco>
  <option timestep="0.002" integrator="Euler"/>
  <default>
    <joint damping="0.08" armature="0.025"/>
    <geom type="capsule" size="0.025" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body>
      <joint axis="0 0 1"/>
      <geom fromto="0 0 0 0 0 0.12" mass="0.75"/>
      <body pos="0 0 0.12">
        <joint axis="0 1 0"/>
        <geom fromto="0 0 0 0.28 0 0" mass="0.80"/>
        <body pos="0.28 0 0">
          <joint axis="0 1 0" armature="0.014"/>
          <geom fromto="0 0 0 0.26 0 0" mass="0.42"/>
          <geom type="sphere" pos="0.26 0 0" mass="{mass}"/>
          <site pos="0.26 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
MASS = (0.0, 0.25, 0.5)
DIRECTIONS = np.array([[1.0, -0.45, 0.2], [-1.0, 0.35, -0.5], [0.2, 1.0, -0.6], [-0.25, -1.0, 0.8]])
DAMPING = np.array([10.0, 11.0, 3.0])
CAP = np.array([2.6, 3.2, 1.2])


def generate():
    """Simulate deterministic forward dynamics with randomized initial conditions."""
    rng = np.random.default_rng(2077)
    models = [mj.MjModel.from_xml_string(XML.format(mass=mass + 0.08)) for mass in MASS]
    ticks = 600
    times = np.arange(0, ticks, STRIDE) * DT
    for i in range(TRAIN + TEST):
        m = int(rng.integers(len(MASS)))
        model = models[m]
        data = mj.MjData(model)
        data.qpos[:] = rng.uniform([-0.6, -0.5, 0.15], [0.6, 0.5, 1.45])
        direction = DIRECTIONS[rng.integers(len(DIRECTIONS))] + rng.normal(0, 0.04, 3)
        data.qvel[:] = direction * rng.uniform(0.35, 1.55)
        onset = PRE + int(rng.integers(6, 23))
        log = np.empty((len(times), 6))
        for tick in range(ticks):
            mj.mj_step1(model, data)
            if tick % STRIDE == 0:
                log[tick // STRIDE, :3] = data.qpos
                log[tick // STRIDE, 3:] = data.site_xpos[0]
            # The plant cancels bias, then applies separately saturated damping.
            data.qfrc_applied[:] = data.qfrc_bias - data.qfrc_passive
            if tick >= onset:
                data.qfrc_applied[:] -= np.clip(DAMPING * data.qvel, -CAP, CAP)
            mj.mj_step2(model, data)
        yield Run(f"m{i}", times, log, [times[SAMPLE]], mode="simulated", payload_kg=MASS[m])


def compare(runs, include_payload):
    if not include_payload:
        runs = [Run(r.name, r.time_s, r.positions, r.requests, mode=r.mode) for r in runs]
    reference = analyze(Trace(tuple(runs[:TRAIN]), JOINTS, True))
    print(
        "payload label",
        include_payload,
        "training measurements",
        Counter(e.status for e in reference.events),
    )
    model = fit(reference)
    profile = model.profiles["simulated"]
    if profile.status != "ready":
        raise ValueError(profile.status)
    # Remove all later samples from the test queries. Only then evaluate estimates.
    prefix = tuple(
        Run(
            r.name,
            r.time_s[: SAMPLE + 1],
            r.positions[: SAMPLE + 1],
            mode=r.mode,
            payload_kg=r.payload_kg,
        )
        for r in runs[TRAIN:]
    )
    rows = [r for r in scan(model, Trace(prefix, JOINTS, True), stride=SAMPLE) if r["time_s"] > 0]
    assert len(rows) == TEST
    print("statuses", Counter(r["status"] for r in rows))

    # Holdout truth is the peak over the entire remaining simulated second,
    # including any displacement after the algorithm's dwell confirmation.
    def peak(run):
        diff = run.positions[SAMPLE:, 3:] - run.positions[SAMPLE, 3:]
        return np.linalg.norm(diff, axis=1).max() * 1000

    def features(event):
        state = event.state
        return [*state.position, *state.velocity, state.point_speed, event.run.payload_kg or 0.0]

    test = analyze(Trace(tuple(runs[TRAIN:]), JOINTS, True))
    assert len(test.events) == TEST and all(e.status == "measured" for e in test.events)
    indices = [i for i, r in enumerate(rows) if r["status"] == "estimated"]
    assert indices and all(rows[i]["run"] == test.events[i].run.name for i in indices)
    truth = np.array([peak(runs[TRAIN + i]) for i in indices])
    fit_events = reference.events[: profile.fit_runs]
    x = np.array([features(e) for e in fit_events])
    y = np.array([peak(e.run) for e in fit_events])
    z = np.array([features(test.events[i]) for i in indices])

    # Nonnegative least squares fits the delay and inverse braking rate.
    def distance_basis(v):
        return np.column_stack((v, v**2))

    coeff = nnls(distance_basis(x[:, -2]), y)[0]
    tree = ExtraTreesRegressor(n_estimators=200, random_state=2077).fit(x, y)
    for name, pred in [
        ("constant deceleration", distance_basis(z[:, -2]) @ coeff),
        ("extra trees", tree.predict(z)),
        ("stopfit", np.array([rows[i]["peak_mm"] for i in indices])),
    ]:
        err = abs(pred - truth)
        print(f"{name:23} MAE {err.mean():.4f} mm  p95 {np.quantile(err, 0.95):.4f} mm")
    covered = sum(
        rows[i]["peak_mm_low"] <= v <= rows[i]["peak_mm_high"]
        for i, v in zip(indices, truth, strict=True)
    )
    widths = [rows[i]["peak_mm_high"] - rows[i]["peak_mm_low"] for i in indices]
    print(f"tip interval hit {covered}/{len(indices)}, median width {np.median(widths):.4f} mm")
    print("unscored", len(rows) - len(indices), "of", len(rows))


if __name__ == "__main__":
    runs = list(generate())
    compare(runs, False)
    compare(runs, True)

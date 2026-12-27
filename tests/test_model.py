"""Whole-run calibration, refusals and release checks."""

from __future__ import annotations

import numpy as np
import pytest

from stopfit import Run, Trace, analyze, compare, fit, scan
from stopfit.compare import _test
from stopfit.model import _rank


def trial(n, speed=1.0, pose=0.0, lag=0.045, sign=1, mode="cancel", payload=0.3):
    t = np.arange(151) * 0.005
    u = t - 0.15
    ramp = speed / 6.0
    x = u - (np.maximum(u - lag, 0) ** 2 - np.maximum(u - lag - ramp, 0) ** 2) / (2 * ramp)
    return Run(str(n), t, (pose + sign * speed * x)[:, None], [0.15], mode, payload)


def cohort(count=48, prefix="train", lag=0.0):
    return Trace(
        tuple(
            trial(f"{prefix}-{i}", speed=0.5 + 0.1 * (i % 8), lag=0.04 + 0.001 * (i % 3) + lag)
            for i in range(count)
        ),
        ("q_a",),
    )


def stop_row(model, run):
    trace = Trace((run,), ("q_a",))
    return scan(model, trace, stride=30)[1]


@pytest.fixture(scope="module")
def reference():
    return analyze(cohort())


@pytest.fixture(scope="module")
def model(reference):
    return fit(reference)


def test_grouped_split(model):
    p = model.profiles["cancel"]
    assert p.status == "ready"
    assert (p.fit_runs, p.calibration_runs, p.supported_runs) == (32, 16, 16)
    assert all(int(e.run.name.split("-")[-1]) < 32 for e in p.curve.train)


def test_recorded_history_only(model):
    r = trial("test")
    mask = r.time_s <= 0.15
    earlier = Run("other", r.time_s[mask], r.positions[mask], mode="cancel", payload_kg=0.3)
    original = stop_row(model, r)
    new = stop_row(model, earlier)
    assert new["status"] == "estimated"
    for k in ("speed_rad_s", "rest_ms", "rest_ms_high", "peak_rad", "distance"):
        assert new[k] == original[k]
    for k in ("rest_ms", "peak_rad"):
        assert new[f"{k}_low"] <= new[k] <= new[f"{k}_high"]


def test_unknown_regimes_never_get_a_number(model):
    for key, runner in (
        ("speed_range", trial("q", speed=1.5)),
        ("pose_range", trial("q", pose=0.05)),
        ("unknown_mode", trial("q", mode="fault")),
        ("direction", trial("q", sign=-1)),
        ("payload_range", trial("q", payload=2.0)),
        ("payload_missing_or_unexpected", trial("q", payload=None)),
    ):
        row = stop_row(model, runner)
        assert row["status"] == key
        assert "peak_rad" not in row
        assert "rest_ms" not in row


def test_insufficient_support_is_measured_by_whole_run(model):
    logs = cohort().runs[:32] + tuple(
        trial(f"last-{i}", pose=0.9 if i >= 8 else 0) for i in range(16)
    )
    poor = fit(analyze(Trace(logs, ("q_a",))))
    p = poor.profiles["cancel"]
    assert p.status == "insufficient_support"
    assert p.supported_runs == 8
    assert p.curve is None
    assert stop_row(poor, trial("q"))["status"] == "insufficient_support"


def test_multiple_requests_share_one_calibration_score():
    runs = []
    for i in range(48):
        sample = trial(i, speed=0.5 + 0.1 * (i % 8))
        t = np.r_[sample.time_s, sample.time_s + 0.755]
        p = np.vstack([sample.positions, sample.positions])
        runs.append(Run(str(i), t, p, [0.15, 0.905], "cancel", 0.3))
    model = fit(analyze(Trace(tuple(runs), ("q_a",))))
    profile = model.profiles["cancel"]
    assert profile.supported_runs == 16
    assert profile.supported_events == 32
    assert len(profile.curve.train) == 64


def test_sparse_pose_speed_combination():
    rows = tuple(
        trial(i, speed=0.5 if i % 2 else 1.2, pose=0.3 if i % 2 else -0.4) for i in range(54)
    )
    model = fit(analyze(Trace(rows, ("q_a",))))
    assert stop_row(model, trial("new", speed=0.5, pose=-0.4))["status"] == "sparse"


def test_unresolved_member_blocks_the_mode():
    t = np.arange(301) * 0.005
    bad = Run("noisy", t, t[:, None], [0.15], "cancel", 0.3)
    a = analyze(Trace(cohort().runs + (bad,), ("q_a",)))
    p = fit(a).profiles["cancel"]
    assert p.status == "unresolved_requests"
    assert p.curve is None


def test_no_automatic_pooling_of_stop_types():
    logs = cohort().runs + (trial("fault", mode="watchdog"),)
    m = fit(analyze(Trace(logs, ("q_a",))))
    assert m.profiles["cancel"].status == "ready"
    assert m.profiles["watchdog"].status == "too_few_runs"


def test_too_few_predictions_and_empty_labels(reference):
    assert fit(reference, 0.99).profiles["cancel"].status == "too_few_runs"
    assert fit(analyze(cohort(21))).profiles["cancel"].status == "too_few_events"
    empty = Trace((Run("none", [0, 0.01], [[0], [1]], []),), ("q_a",))
    assert fit(analyze(empty)).profiles["default"].status == "no_requests"
    assert _rank(9, 0.9) == 9 and _rank(8, 0.9) == 9
    assert _rank(99, 0.99) == 99


def test_xyz_only_target():
    rows = []
    for src in cohort().runs:
        x = src.positions[:, 0]
        rows.append(Run(src.name, src.time_s, np.c_[x, -x, 0 * x], src.requests))
    point = Trace(tuple(rows), has_point=True)
    model = fit(analyze(point))
    candidate = scan(model, Trace((rows[0],), has_point=True), stride=30)[1]
    assert candidate["status"] == "estimated"
    assert candidate["peak_mm"] > 25.0
    assert "peak_rad" not in candidate


def test_invalid_model_requests(model, reference):
    for value in [0.499, 1.0, True, float("nan")]:
        with pytest.raises(ValueError):
            fit(reference, value)
    for value in [0, -1, 1.2, True]:
        with pytest.raises(ValueError):
            scan(model, cohort(1), stride=value)
    with pytest.raises(ValueError):
        scan(model, Trace(cohort(1).runs, ("q_b",)))


def test_compare_identifies_added_lag(reference):
    _, unchanged = compare(reference, analyze(cohort(30, "same")))
    assert unchanged.status == "no_shift_detected"
    _, drift = compare(reference, analyze(cohort(30, "shift", lag=0.080)))
    assert drift.status == "shift"
    assert drift.modes[0]["corrected_p"] <= 0.01
    assert all(r["above_band"] for r in drift.rows)
    assert all(70 < r["delta_rest_ms"] < 90 for r in drift.rows)


def test_compare_no_reuse_and_unresolved(reference):
    with pytest.raises(ValueError, match="distinct"):
        compare(reference, reference)
    with pytest.raises(ValueError):
        compare(reference, analyze(cohort(1, "q")), alpha=0.0)
    _, small = compare(reference, analyze(cohort(4, "small")))
    assert small.status == "incomplete"
    other = Trace((Run("fresh", [0, 0.01], [[0], [1]]),), ("q_a",))
    with pytest.raises(ValueError, match="labelled"):
        compare(reference, analyze(other))
    _, failed = compare(
        reference, analyze(Trace((Run("short", [0, 0.01], [[0], [1]], [0.0], "cancel"),), ("q_a",)))
    )
    assert failed.status == "incomplete"
    assert failed.rows[0]["status"] == "short_history"


def test_compare_midrank_ties_and_direction():
    assert _test([1.0] * 6, [1.0] * 6) == (1.0, 0.5)
    assert _test([2.0] * 6, [1.0] * 6) == (1.0, 0.0)
    assert _test([2.0] * 8, [3.0] * 8)[1] == 1.0
    _, p = _test([1.0, 2.0, 2.0], [1.0, 1.0, 2.0])
    assert p == pytest.approx(1 / 3)


def test_time_origin_roundoff_cannot_create_a_shift():
    t = np.arange(201) * 0.01
    p = np.minimum(0.55, t)[:, None]
    ref = tuple(Run(f"r{i}", t, p, [0.25]) for i in range(32))
    new = tuple(Run(f"s{i}", t + 8, p, [8.25]) for i in range(10))
    _, result = compare(analyze(Trace(ref, ("q",))), analyze(Trace(new, ("q",))))
    assert result.status == "no_shift_detected"
    assert result.modes[0]["trial_larger"] == 0.5
    assert result.modes[0]["p_value"] == 1.0
    assert all(not row["above_band"] for row in result.rows)

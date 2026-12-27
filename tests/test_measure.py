import numpy as np
import pytest

from stopfit import Run, Settings, Trace, analyze, fit


def event(t, q, request=0.2, point=False):
    positions = np.asarray(q).reshape(len(t), -1)
    run = Run("one", t, positions, [request])
    d = positions.shape[1] - (3 if point else 0)
    trace = Trace((run,), tuple(f"q{i}" for i in range(d)), point)
    return analyze(trace).events[0]


def test_known_delayed_ramp_with_side_motion():
    t = np.arange(501) * 0.002
    x = t - 0.2
    s = 1.25 * (x - (np.maximum(x - 0.04, 0) ** 2 - np.maximum(x - 0.24, 0) ** 2) / 0.4)
    e = event(t, np.c_[s, -s / 2])
    assert e.status == "measured"
    assert e.rest_ms == pytest.approx(236)
    assert e.confirmed_ms == pytest.approx(336)
    assert e.drop10_ms == pytest.approx(62)
    assert e.peak_rad == pytest.approx(0.175)
    assert e.axis_peaks == pytest.approx([0.175, 0.0875])
    assert e.profile.status == "fitted"
    assert e.profile.lag_ms == pytest.approx(40, abs=0.2)
    assert e.profile.deceleration == pytest.approx(6.25, rel=0.005)


@pytest.mark.parametrize("seed", range(12))
def test_jittered_unwrapped_joint_reaches_reported_endpoint(seed):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.003, 0.006, 180))
    delay = rng.uniform(0.026, 0.060)
    ramp = rng.uniform(0.11, 0.27)
    v = rng.uniform(0.65, 1.25) * (-1.0) ** seed
    x = t - 0.20
    s = v * (
        x - (np.maximum(x - delay, 0) ** 2 - np.maximum(x - delay - ramp, 0) ** 2) / (2 * ramp)
    )
    e = event(t, s)
    assert e.status == "measured"
    assert e.peak_rad == pytest.approx(abs(v) * (delay + ramp / 2), abs=1e-8)
    assert e.profile.status == "fitted"
    assert e.profile.lag_ms == pytest.approx(delay * 1000, abs=0.5)
    assert e.profile.deceleration == pytest.approx(abs(v) / ramp, rel=0.01)
    assert e.confirmed_ms >= e.rest_ms + 100 - 1e-8


def test_xyz_offset_path_and_reversal():
    t = np.arange(100) / 100
    s = np.minimum(t, 0.3) - np.clip(t - 0.3, 0, 0.05)
    pos = np.c_[0.6 * s, 0.8 * s, 0 * t]
    e = event(t, pos, point=True)
    assert e.rest_ms == pytest.approx(150)
    assert e.peak_mm == pytest.approx(100)
    assert e.final_mm == pytest.approx(50)
    assert e.path_mm == pytest.approx(150)
    assert e.profile.status == "poor_fit"
    assert e.peak_rad is None


def test_interpolated_request_with_joint_and_point():
    t = np.arange(101) / 100
    q = np.minimum(t, 0.30)
    xyz = np.c_[np.minimum(t, 0.34), 0 * t, 0 * t]
    e = event(t, np.c_[q, xyz], request=0.205, point=True)
    assert e.rest_ms == pytest.approx(135)
    assert e.peak_rad == pytest.approx(0.095)
    assert e.peak_mm == pytest.approx(135)
    assert e.state.position[0] == pytest.approx(0.2)
    assert e.state.joint_speed == pytest.approx(1)


def test_rebound_breaks_dwell():
    t = np.arange(100) / 100
    q = np.minimum(t, 0.30) + np.clip(t - 0.39, 0, 0.1) - np.clip(t - 0.7, 0, 0.1)
    e = event(t, q)
    assert e.rest_ms == pytest.approx(290)
    assert e.confirmed_ms == pytest.approx(390)
    assert e.resumed is True


def test_quiet_spanning_last_sample_is_included():
    t = np.arange(41) / 100
    q = np.minimum(t, 0.30)
    assert event(t, q).status == "measured"
    assert event(t[:-1], q[:-1]).status == "truncated"


def test_end_before_next_request():
    t = np.arange(110) / 100
    q = np.minimum(t, 0.3) + np.clip(t - 0.35, 0, 0.4)
    r = Run("1", t, q[:, None], [0.2, 0.35, 0.65])
    events = analyze(Trace((r,), ("q",))).events
    assert [e.status for e in events] == ["overlap", "weak_entry", "measured"]


def test_no_drop_produces_explicit_censoring():
    t = np.arange(200) / 100
    assert event(t, t).status == "no_rest"
    assert event(t, np.zeros_like(t)).status == "weak_entry"
    assert event(t, np.minimum(t, 0.2)).status == "motion_unresolved"
    assert event(t, t, request=0).status == "short_history"
    assert event(t, t, request=t[-1]).status == "truncated"


def test_gaps_never_count_towards_dwell_or_velocity():
    t = np.arange(200) / 100
    after = t[(t <= 0.34) | (t >= 0.46)]
    assert event(after, np.minimum(after, 0.30)).status == "sample_gap"
    before = t[(t <= 0.10) | (t >= 0.19)]
    assert event(before, np.minimum(before, 0.3)).status == "history_gap"
    through = t[(t <= 0.2) | (t >= 0.35)]
    assert event(through, np.minimum(through, 0.3), request=0.205).status == "sample_gap"


def test_marker_free_pauses_cannot_train():
    t = np.arange(200) / 100
    q = np.minimum(t, 0.3) + np.clip(t - 0.6, 0, 0.35)
    tr = Trace((Run("r", t, q[:, None]),), ("q",))
    a = analyze(tr)
    assert len(a.measured) == 2
    assert [e.resumed for e in a.measured] == [True, False]
    assert all(e.kind == "pause" and e.profile is None for e in a.events)
    with pytest.raises(ValueError, match="pauses"):
        fit(a)


def test_marker_free_restart_must_be_observed_before_gap_or_horizon():
    t = np.arange(200) / 100
    q = np.minimum(t, 0.25) + np.maximum(t - 0.6, 0)
    keep = (t <= 0.55) | (t > 0.61)
    tr = Trace((Run("r", t, q[:, None]), Run("gap", t[keep], q[keep, None])), ("q",))
    assert [e.resumed for e in analyze(tr).events] == [True, False]
    short = analyze(tr, Settings(horizon_s=0.2))
    assert [e.resumed for e in short.events] == [False, False]


def test_quiet_includes_exact_threshold_speed():
    t = np.arange(201) / 100
    q = np.minimum(t, 0.5) + np.maximum(t - 0.5, 0) * 0.02
    e = event(t, q)
    assert e.rest_ms == pytest.approx(300)
    assert e.resumed is False
    assert event(t, q + np.maximum(t - 0.5, 0) * 1e-6).status == "no_rest"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dwell_s=1.0),
        dict(point_tol=True),
        dict(gap_s=0.0),
        dict(history_s=np.inf),
        dict(joint_tol=-0.1),
    ],
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)

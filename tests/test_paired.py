"""Independent analytic trajectories, clock and support tests for replay comparisons."""

import csv
import json

import numpy as np
import pytest

from stopfit import ReplayLimits, compare_replays
from stopfit.cli import main


def wave(t):
    return 0.6 * np.sin(2.4 * t) + 0.3 * np.cos(6 * t) + 0.05 * np.sin(10.5 * t)


def write(path, t, q, u=None, *, name="base", run="demo"):
    if u is None:
        u = wave(t)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "run", "q_" + name, "cmd_" + name])
        writer.writerows((time, run, value, cmd) for time, value, cmd in zip(t, q, u, strict=True))
    return path


def pair(tmp_path, t, old, new, command=None, **kwargs):
    a = write(tmp_path / "old.csv", t, old, command)
    b = write(tmp_path / "new.csv", t, new, command)
    report = compare_replays(a, b, **kwargs)
    json.dumps(report, allow_nan=False)
    return report["rows"][0]


@pytest.mark.parametrize("hz", [50, 100, 250])
@pytest.mark.parametrize("delay", [-0.0413, 0.0, 0.0377])
def test_gain_and_signed_fractional_shift_at_multiple_rates(tmp_path, hz, delay):
    t = np.arange(hz * 12) / hz
    q = wave(t - 0.04)
    new = 1.08 * wave(t - 0.04 - delay) + 0.02
    row = pair(tmp_path, t, q, new, preview=False)
    assert "trace" not in row
    assert row["status"] == "exceeded"
    assert row["delay_ms"] == pytest.approx(delay * 1000, abs=0.3)
    assert row["gain_pct"] == pytest.approx(8, abs=0.08)
    expected = 100 * (0.02 + row["center"] * 0.08) / row["span"]
    assert row["bias_pct"] == pytest.approx(expected, abs=0.08)
    assert ("delay_ms" in row["exceeded"]) == bool(delay)
    assert "gain_pct" in row["exceeded"]
    assert row["residual_pct"] < 0.1


def test_gain_independent_bias_definition(tmp_path):
    t = np.arange(1200) / 100
    q = wave(t) + 10
    r = pair(tmp_path, t, q, q + 0.2, q)
    assert r["delay_ms"] == pytest.approx(0, abs=1e-7)
    assert r["gain_pct"] == pytest.approx(0, abs=1e-7)
    assert r["exceeded"] == ["bias_pct"]
    assert r["bias_pct"] == pytest.approx(20 / r["span"])


def test_trimmed_fit_does_not_hide_large_raw_errors(tmp_path):
    t = np.arange(1600) / 100
    q = wave(t)
    new = wave(t - 0.033)
    new[657:704] += 0.3
    r = pair(tmp_path, t, q, new, limits=ReplayLimits(residual_pct=1.0))
    assert r["delay_ms"] == pytest.approx(33, abs=0.2)
    assert r["peak_residual_pct"] > 15
    assert r["residual_pct"] > 1
    assert r["exceeded"] == ["delay_ms", "residual_pct"]
    preview = r["trace"]
    raw = np.max(np.abs(np.array(preview["fit"]) - preview["after"]))
    assert 100 * raw / r["span"] == pytest.approx(r["peak_residual_pct"])


def test_relative_origin_and_irregular_timestamps(tmp_path):
    rng = np.random.default_rng(491)
    t = np.cumsum(rng.uniform(0.009, 0.011, size=1400))
    a = write(tmp_path / "old.csv", t, wave(t))
    b = write(tmp_path / "new.csv", t + 500, wave(t - 0.015), wave(t))
    r = compare_replays(a, b)["rows"][0]
    assert r["status"] == "within"
    assert r["delay_ms"] == pytest.approx(15, abs=0.2)


def test_command_validation_sees_omitted_axes_and_both_clocks(tmp_path):
    for k, hz in enumerate((50, 100)):
        t = np.arange(12 * hz + 1) / hz
        # The command on axis a is exactly the same continuous polyline.
        tk = np.arange(601) / 50
        u = np.interp(t, tk, wave(tk))
        with (tmp_path / f"{k}.csv").open("w") as f:
            f.write("time_s,q_a,q_b,cmd_a,cmd_b\n")
            for i, stamp in enumerate(t):
                f.write(f"{stamp},{u[i]},0,{u[i]},{int(k == 1 and i == 501)}\n")
    for first in [0, 1]:
        r = compare_replays(tmp_path / f"{first}.csv", tmp_path / f"{1 - first}.csv", axes=[0])
        assert r["status"] == "incomplete"
        row = r["rows"][0]
        assert row["reason"] == "command_changed"
        assert row["max_command_error"] == 1
        assert "delay_ms" not in row


def test_changed_speed_is_not_an_estimated_delay(tmp_path):
    t = np.arange(1000) / 100
    a = write(tmp_path / "old.csv", t, wave(t))
    b = write(tmp_path / "new.csv", t, wave(t * 0.8), wave(t * 0.8))
    assert compare_replays(a, b)["rows"][0]["reason"] == "command_changed"


@pytest.mark.parametrize("frequency", [8, 10, 12])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_periodic_alias_may_fall_between_grid_points(tmp_path, frequency, interpolation):
    t = np.arange(1200) / 100
    q = np.sin(2 * np.pi * frequency * t)
    y = np.sin(2 * np.pi * frequency * (t - 0.025))
    r = pair(tmp_path, t, q, y, q, interpolation=interpolation)
    assert r["reason"] == "ambiguous"
    assert "delay_ms" not in r


def test_affine_delay_can_be_an_offset(tmp_path):
    t = np.arange(1200) / 100
    row = pair(tmp_path, t, t, t - 0.025, t)
    assert row["reason"] == "ambiguous"


def test_frozen_axis_and_reversed_mapping(tmp_path):
    t = np.arange(1200) / 100
    assert pair(tmp_path, t, t * 0, t * 0)["reason"] == "little_motion"
    assert pair(tmp_path, t, -wave(t), wave(t))["reason"] == "weak_tracking"


def test_variable_shift_has_no_global_estimate(tmp_path):
    t = np.arange(1200) / 100
    new = wave(t - np.where(t < 8, 0, 0.07))
    row = pair(tmp_path, t, wave(t), new)
    assert row["reason"] == "variable_response"
    assert "delay_ms" not in row
    assert row["segments"][-1]["delay_ms"] == pytest.approx(70, abs=0.4)


def test_search_limit_is_never_a_measurement(tmp_path):
    t = np.arange(1200) / 100
    row = pair(tmp_path, t, wave(t), wave(t - 0.17))
    assert row["reason"] == "search_boundary"
    assert "delay_ms" not in row


def test_low_pass_filter_can_look_like_delay_without_a_transport_change(tmp_path):
    t = np.arange(2400) / 200
    q = wave(t)
    filtered = q.copy()
    for i in range(1, len(t)):
        filtered[i] = 0.9 * filtered[i - 1] + 0.1 * q[i]
    row = pair(tmp_path, t, q, filtered)
    assert row["delay_ms"] == pytest.approx(43.86, abs=0.1)
    assert row["exceeded"] == ["delay_ms"]


def test_command_tolerance_is_independent_of_output_budgets(tmp_path):
    t = np.arange(800) / 100
    a = write(tmp_path / "old.csv", t, wave(t))
    b = write(tmp_path / "new.csv", t, wave(t), wave(t) + 0.0001)
    assert compare_replays(a, b)["status"] == "incomplete"
    limits = ReplayLimits(command_tol=0.0002)
    assert compare_replays(a, b, limits=limits)["status"] == "within"


def test_missing_run_and_schema_change(tmp_path):
    t = np.arange(1200) / 100
    a = write(tmp_path / "old.csv", t, wave(t))
    b = write(tmp_path / "new.csv", t, wave(t), run="new")
    r = compare_replays(a, b)
    assert r["status"] == "incomplete"
    assert [e["reason"] for e in r["rows"]] == ["missing_after", "missing_before"]
    write(b, t, wave(t), name="a")
    with pytest.raises(ValueError, match="axes"):
        compare_replays(a, b)


def test_bad_clock_and_changed_duration(tmp_path):
    t = np.arange(1200) / 100
    a = write(tmp_path / "old.csv", t, wave(t))
    b = write(tmp_path / "new.csv", t[:-20], wave(t[:-20]))
    assert compare_replays(a, b)["rows"][0]["reason"] == "duration_changed"
    t[500:] += 0.05
    assert pair(tmp_path, t, wave(t), wave(t))["reason"] == "sample_gap"
    short = t[:100]
    assert pair(tmp_path, short, wave(short), wave(short))["reason"] == "short_record"
    sparse = np.arange(140) / 10
    assert pair(tmp_path, sparse, wave(sparse), wave(sparse))["reason"] == "coarse_clock"


@pytest.mark.parametrize(
    "options",
    [
        {"gain_pct": False},
        {"search_ms": 20},
        {"delay_ms": -1},
        {"residual_pct": np.inf},
        {"command_tol": float("nan")},
        {"bias_pct": -1},
    ],
)
def test_invalid_limits(options):
    with pytest.raises(ValueError):
        ReplayLimits(**options)


def test_demo_ci_and_file_guards(tmp_path):
    d = tmp_path / "demo"
    assert main(["diff", "--demo", "--out", str(d)]) == 0
    assert main(["diff", "--demo", "--out", str(d)]) == 2
    h = json.loads((d / "diff.json").read_text())
    assert h["counts"] == {"within": 2, "exceeded": 3, "incomplete": 1}
    elbow = h["rows"][0]
    assert elbow["after_rmse"] < elbow["before_rmse"]
    assert elbow["delay_ms"] == pytest.approx(40, abs=0.1)
    a, b = str(d / "before.csv"), str(d / "after.csv")
    assert main(["diff", a, a, "--out", str(tmp_path / "same")]) == 0
    assert main(["diff", a, b, "--out", str(tmp_path / "changed")]) == 3
    assert main(["diff", a, b, "--axes", "4", "--out", str(tmp_path / "variable")]) == 3
    assert (
        main(["diff", a, b, "--axes", "1", "--delay-ms", "40", "--out", str(tmp_path / "tuned")])
        == 0
    )
    for args in [[], [a], [a, b, "--axes", "-1"], [a, b, "--axes", "1,1"], [a, b, "--demo"]]:
        assert main(["diff", *args, "--out", str(tmp_path / "invalid")]) == 2


def test_html_and_csv_preserve_untrusted_labels(tmp_path):
    t = np.arange(1200) / 100
    bad = "=</script><b>run</b>"
    a = str(write(tmp_path / "old.csv", t, wave(t), run=bad))
    assert main(["diff", a, a, "--out", str(tmp_path)]) == 0
    html = (tmp_path / "report.html").read_text()
    assert bad not in html and "__DIFF_DATA__" not in html
    assert json.loads((tmp_path / "diff.json").read_text())["rows"][0]["run"] == bad
    assert (tmp_path / "diff.csv").read_text().splitlines()[1].startswith("'")


def test_parquet_replay(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    t = np.arange(1200) / 100
    path = tmp_path / "test.parquet"
    positions = np.c_[wave(t), wave(t + 0.06)].tolist()
    pq.write_table(
        pa.table(
            {
                "episode_index": np.full(len(t), 4),
                "timestamp": t,
                "observation.state": positions,
                "action": positions,
            }
        ),
        path,
    )
    r = compare_replays(path, path, axes=[1])
    assert r["status"] == "within"
    assert r["rows"][0]["axis"] == "axis 1"


@pytest.mark.parametrize("gain", [1.0, 0.92])
@pytest.mark.parametrize("delay", [-0.010, 0.010])
def test_cubic_preserves_gain_on_smooth_half_sample_shifts(tmp_path, gain, delay):
    t = np.arange(600) / 50

    def response(time):
        return 0.01 * (np.sin(2 * np.pi * 6 * time) + 0.3 * np.sin(2 * np.pi * 0.73 * time))

    old = response(t)
    new = gain * response(t - delay)
    row = pair(tmp_path, t, old, new, old, interpolation="cubic")
    assert row["status"] == ("within" if gain == 1 else "exceeded")
    assert row["delay_ms"] == pytest.approx(delay * 1000, abs=0.1)
    assert row["gain_pct"] == pytest.approx(100 * (gain - 1), abs=0.8)
    assert row["residual_pct"] < 0.1
    for segment in row["segments"]:
        assert segment["gain_pct"] == pytest.approx(100 * (gain - 1), abs=0.8)


def test_cubic_clock_guard_and_mode_validation(tmp_path):
    t = np.arange(600) / 50
    t[20] += 0.015
    a = write(tmp_path / "old.csv", t, wave(t))
    assert compare_replays(a, a) == compare_replays(a, a, interpolation="linear")
    assert compare_replays(a, a)["status"] == "within"
    row = compare_replays(a, a, interpolation="cubic")["rows"][0]
    assert row["reason"] == "uneven_reference_clock"
    assert row["status"] == "incomplete"
    with pytest.raises(ValueError, match="interpolation"):
        compare_replays(a, a, interpolation="unknown")


def test_cubic_does_not_change_command_matching(tmp_path):
    t = np.arange(601) / 50
    fine = np.arange(1201) / 100
    old = write(tmp_path / "old.csv", t, wave(t))
    new = write(tmp_path / "new.csv", fine, wave(fine), np.interp(fine, t, wave(t)))
    assert (
        main(["diff", str(old), str(new), "--interpolation", "cubic", "--out", str(tmp_path)]) == 0
    )
    report = json.loads((tmp_path / "diff.json").read_text())
    assert report["interpolation"] == "cubic"
    assert report["rows"][0]["max_command_error"] == 0

"""An independent set of hold-window oracles. No labeled stops or actuator model."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from stopfit.holds import main, measure_holds, save_holds


def table(tmp_path, rows, header="time_s,run,q_joint,cmd_joint"):
    path = tmp_path / "trace.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split(","))
        w.writerows(rows)
    return path


def test_peak_is_signed_separately_and_endpoints_can_miss_it(tmp_path):
    p = table(
        tmp_path,
        [
            (0, "a", 0, 1),
            (0.1, "a", 1, 3),
            (0.2, "a", -4, 3),
            (0.4, "a", 2, 3),
            (0.5, "a", 1, 3),
            (0.6, "a", 50, 4),
            (0, "b", 0, 1),
            (0.1, "b", 2, 3),
            (0.2, "b", 2, 3),
            (0.3, "b", 2, 3),
            (0.4, "b", 2, 3),
            (0.5, "b", 2, 3),
        ],
    )
    r = measure_holds(p)
    a, b = r["events"]
    assert (a["peak"], a["terminal"], a["samples"]) == (5, False, 4)
    assert a["trace"]["displacement"][0][1] == -5
    assert a["peak_after_s"] == pytest.approx([0.1])
    assert a["final_by_axis"] == [0]
    assert b["flat_state"] and b["terminal"]
    assert b["start_index"] == 1 and b["run"] == "b"


def test_no_inference_over_gaps_initial_plateaus_or_silent_end(tmp_path):
    p = table(
        tmp_path,
        [(i / 10, "a", i, 0) for i in range(10)]
        + [(1.0, "a", 0, 1), (1.1, "a", 1, 1), (2.0, "a", 2, 1), (2.1, "a", 3, 2)],
    )
    assert measure_holds(p)["events"] == []
    assert main([str(p), "--out", str(tmp_path / "stats")]) == 3
    assert (tmp_path / "stats/index.html").exists()


def test_irregular_time_does_not_include_later_observation(tmp_path):
    p = table(
        tmp_path, [(0, 1, 0, 1), (0.1, 1, 1, 2), (0.25, 1, 2, 2), (0.44, 1, 8, 2), (0.51, 1, 50, 2)]
    )
    (e,) = measure_holds(p)["events"]
    assert e["sample_span_s"] == pytest.approx(0.34)
    assert e["peak"] == 7
    assert not measure_holds(p, max_gap=0.12)["events"]


@pytest.mark.parametrize("hz", [20, 25, 50, 100, 125, 250])
def test_exact_rate_at_gap_threshold(tmp_path, hz):
    p = table(tmp_path, [(i / hz, "a", i, int(i >= 5)) for i in range(hz + 1)])
    assert len(measure_holds(p, max_gap=1 / hz)["events"]) == 1
    assert not measure_holds(p, max_gap=0.999 / hz)["events"]


def test_axis_selection_reorders_consistently(tmp_path):
    p = table(
        tmp_path,
        [(i * 0.1, "a", i, i + 1, i * 2, int(i > 0)) for i in range(8)],
        "time_s,run,q_a,cmd_b,q_b,cmd_a",
    )
    assert measure_holds(p)["events"] == []
    r = measure_holds(p, axes=[0])
    assert r["names"] == ["a"] and r["events"][0]["peak"] == 4
    for axes in ([0, 0], [], [1, 2], [-1], [True]):
        with pytest.raises(ValueError):
            measure_holds(p, axes=axes)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0])
def test_parameters_and_clock_errors(tmp_path, bad):
    p = table(tmp_path, [(0, "a", 1, 1), (bad, "a", 2, 2)])
    with pytest.raises(ValueError):
        measure_holds(p)
    with pytest.raises(ValueError):
        measure_holds(p, window=bad)
    with pytest.raises(ValueError):
        measure_holds(p, max_gap=bad)


def test_runs_must_be_contiguous_and_signals_finite(tmp_path):
    p = table(tmp_path, [(0, "x", 1, 1), (0, "y", 1, 2), (1, "x", 1, 2)])
    assert main([str(p)]) == 2
    p = table(tmp_path, [(0, "x", float("nan"), 1)])
    with pytest.raises(ValueError, match="finite"):
        measure_holds(p)


def test_self_contained_report_preserves_inputs(tmp_path):
    run = "  =x</script><footer>"
    p = table(tmp_path, [(i / 10, run, i, int(i > 0)) for i in range(8)])
    r = measure_holds(p)
    save_holds(r, tmp_path)
    assert run not in (tmp_path / "index.html").read_text()
    assert json.loads((tmp_path / "holds.json").read_text())["events"][0]["run"] == run
    assert (tmp_path / "holds.csv").read_text().splitlines()[1].startswith("'")
    with pytest.raises(ValueError, match="already exist"):
        save_holds(r, tmp_path)


def test_fuzz_against_exhaustive_window_enumeration(tmp_path):
    rng = np.random.default_rng(94)
    for _ in range(20):
        t = np.arange(600) * 0.02
        q = rng.normal(size=len(t))
        a = (rng.random(len(t)) < 0.1).cumsum()
        p = table(tmp_path, zip(t, ["one"] * len(t), q, a, strict=True))
        n = int(rng.integers(2, 14))
        events = measure_holds(p, window=n * 0.02)["events"]
        oracle = {}
        for i in range(1, len(t) - n):
            if a[i] != a[i - 1] and all(a[j] == a[i] for j in range(i + 1, i + n + 1)):
                oracle[i] = max(abs(q[j] - q[i]) for j in range(i, i + n + 1))
        assert {e["start_index"]: e["peak"] for e in events} == oracle


def test_lerobot_files_join_across_shards_but_not_episodes(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    folder = tmp_path / "data" / "chunk-000"
    folder.mkdir(parents=True)
    for j in range(2):
        values = np.arange(4) + j * 4
        pq.write_table(
            pa.table(
                {
                    "episode_index": [12] * 4,
                    "timestamp": np.asarray(values * 0.1, dtype="float32"),
                    "observation.state": [[i, -i] for i in values.tolist()],
                    "action": [[int(i > 0), 2] for i in values],
                    "unused_field": ["unused"] * 4,
                }
            ),
            folder / f"file-00{j}.parquet",
        )
    report = measure_holds(tmp_path, axes=[1, 0])
    assert report["names"] == ["axis 1", "axis 0"]
    (e,) = report["events"]
    assert e["final_by_axis"] == [-4.0, 4.0]
    assert not measure_holds(folder / "file-001.parquet")["events"]

"""Data boundaries matter more than a perfect fit to bad rows."""

from pathlib import Path

import numpy as np
import pytest

from stopfit import Run, Trace, read_csv


def write(tmp_path: Path, text: str, name="run.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8-sig")
    return path


def test_rising_edges_and_run_boundary(tmp_path):
    log = write(
        tmp_path,
        "time_s,run,q_a,q_b,stop,mode,payload_kg\n"
        "0,A,0,1,0,A,1.2\n.1,A,0,1,1,A,1.2\n.2,A,0,1,1,A,1.2\n"
        "0,B,0,0,True,B,0\n.1,B,0,0,false,B,0\n.2,B,0,0,1,B,0\n",
    )
    trace = read_csv(log)
    assert trace.joints == ("q_a", "q_b")
    assert trace.runs[0].requests.tolist() == [0.1]
    assert trace.runs[1].requests.tolist() == [0, 0.2]
    assert trace.runs[1].payload_kg == 0
    assert trace.runs[0].mode == "A"
    assert not read_csv(log, pauses=True).labelled


def test_custom_mapping_and_asynchronous_sidecar(tmp_path):
    log = write(tmp_path, "t,j1,l,z,y,x\n0,4,0,1,2,3\n.1,5,1,4,5,6\n")
    marks = write(tmp_path, "time_s\n0.045\n", "requests.csv")
    tr = read_csv(log, events=marks, time="t", joints=["j1"], xyz=["x", "y", "z"])
    assert tr.axes == ("j1", "x_m", "y_m", "z_m")
    assert tr.runs[0].positions.tolist() == [[4, 3, 2, 1], [5, 6, 5, 4]]
    assert tr.runs[0].requests.tolist() == [0.045]
    with pytest.raises(ValueError, match="both"):
        read_csv(log, time="t", joints=["j1"], stop="l", events=marks)
    with pytest.raises(ValueError, match="either"):
        read_csv(log, pauses=True, events=marks)


def test_run_specific_sidecar(tmp_path):
    log = write(tmp_path, "run,time_s,q_a\nA,0,0\nA,1,1\nB,2,2\nB,3,3\n")
    marks = write(tmp_path, "run,time_s\nB,2.25\n", "marks.csv")
    a, b = read_csv(log, events=marks).runs
    assert a.requests is not None and len(a.requests) == 0
    assert b.requests.tolist() == [2.25]
    marks.write_text("run,time_s\nC,2.25\n")
    with pytest.raises(ValueError, match="unknown"):
        read_csv(log, events=marks)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        ("", "headers"),
        ("q_a,time_s\n", "no data"),
        ("time_s,time_s\n0,0\n", "headers"),
        ("time_s,q_a\n0\n", "wrong width"),
        ("time_s,q_a\n0,1\n0,2\n", "increase"),
        ("time_s,q_a\n.1,1\n.09,2\n", "increase"),
        ("time_s,q_a\n0,1\n.1,NaN\n", "finite"),
        ("time_s,q_a\ninf,1\n.1,2\n", "finite"),
        ("time_s,q_a\n0,1\n.1,\n", "finite"),
        ("time_s,q_a,stop\n0,1,2\n.1,2,1\n", "0/1"),
        ("time_s,other\n0,1\n.1,2\n", "expected q"),
        ("time_s,x_m,y_m\n0,1,2\n.1,2,3\n", "z_m"),
        ("time_s,q_a,mode\n0,1,pos\n.1,2,vel\n", "constant"),
        ("time_s,q_a,payload_kg\n0,1,0\n.1,2,1\n", "constant"),
        ("time_s,q_a,payload_kg\n0,1,-2\n.1,2,-2\n", "payload"),
        ("time_s,q_a,run\n0,0,a\n1,1,a\n2,2,b\n3,3,b\n4,4,a\n5,5,a\n", "unique"),
    ],
)
def test_bad_csv(tmp_path, data, reason):
    with pytest.raises(ValueError, match=reason):
        read_csv(write(tmp_path, data))


@pytest.mark.parametrize(
    "kwargs",
    [dict(xyz=["q_a"]), dict(joints=["time_s"]), dict(stop="halt"), dict(joints=["x", "x"])],
)
def test_invalid_columns(tmp_path, kwargs):
    with pytest.raises(ValueError):
        read_csv(write(tmp_path, "time_s,q_a\n0,1\n1,2\n"), **kwargs)


@pytest.mark.parametrize("requests", [[0.1, -0.1], [1.1], [0.5, 0.5], [float("inf")], [True]])
def test_invalid_requests(requests):
    with pytest.raises(ValueError):
        Run("r", [0, 1], [[0], [1]], requests)


@pytest.mark.parametrize(
    "values",
    [[[1], [True]], [[1], ["2"]], [[np.inf], [0]], [[1 + 2j], [0]], [0, 1], [[0], [1], [2]]],
)
def test_invalid_positions(values):
    with pytest.raises(ValueError):
        Run("r", [0, 1], values)


def test_trace_contract_and_copy():
    values = np.array([[1], [2]])
    a = Run("a", [0, 1], values)
    values[0, 0] = 45
    assert a.positions[0, 0] == 1
    with pytest.raises(ValueError):
        a.positions[0, 0] = 20
    with pytest.raises(ValueError):
        Trace(())
    with pytest.raises(ValueError):
        Trace((a,), ("q",), True)
    with pytest.raises(ValueError):
        Trace((a,), ("q", "q"))
    with pytest.raises(ValueError):
        Trace((a, Run("b", [0, 1], values, [0])), ("q",))
    with pytest.raises(ValueError):
        Trace((a, Run("b", [0, 1], values, payload_kg=1)), ("q",))

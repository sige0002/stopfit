import csv
import json
import subprocess
import sys

import pytest

from stopfit.cli import main
from stopfit.demo import generate


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    generate(d)
    return d


def test_demo_and_offline_report(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["n_measured"] == 120
    assert summary["synthetic"]
    assert summary["scan"]["n_estimated"] == 139
    assert summary["scan"]["statuses"]["short_history"] == 7
    html = (tmp_path / "report.html").read_text()
    assert "__STOPFIT_DATA__" not in html
    assert "https://" not in html
    assert main(["demo", "--out", str(tmp_path)]) == 2


def test_analyze_pauses_and_preserve_existing(files, tmp_path):
    args = ["analyze", str(files / "stops.csv"), "--pauses", "--out", str(tmp_path)]
    assert main(args) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["kind"] == "pause"
    assert summary["profiles"] == []
    assert summary["n_measured"] == 120
    manifest = (tmp_path / "summary.json").read_bytes()
    assert main(args) == 2
    assert manifest == (tmp_path / "summary.json").read_bytes()


def test_partially_supported_scan(files, tmp_path):
    args = ["scan", str(files / "stops.csv"), str(files / "path.csv"), "--out", str(tmp_path)]
    assert main(args) == 3
    with (tmp_path / "predictions.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 181
    assert any(r["status"] == "speed_range" and not r["peak_mm"] for r in rows)
    assert any(r["status"] == "estimated" and r["peak_mm"] for r in rows)


def test_compare(files, tmp_path):
    args = ["compare", str(files / "stops.csv"), str(files / "later.csv"), "--out", str(tmp_path)]
    assert main(args) == 3
    assert (tmp_path / "comparison.csv").exists()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["comparison"]["status"] == "shift"


def test_unlabelled_data_cannot_train_a_model(files, tmp_path):
    args = ["scan", str(files / "path.csv"), str(files / "path.csv"), "--out", str(tmp_path)]
    assert main(args) == 2
    assert not list(tmp_path.iterdir())


def test_explicit_stop_column_cannot_fall_back_to_pauses(files, tmp_path, capsys):
    args = ["analyze", str(files / "path.csv"), "--out", str(tmp_path)]
    assert main([*args, "--stop", "stop"]) == 2
    assert "missing requested stop channel" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_custom_columns_and_exit_status(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text(
        "t,halt,l,r\n"
        + "\n".join(f"{i / 100},{int(i == 15)},{min(0.24, i / 100)},0" for i in range(51))
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "stopfit",
            "analyze",
            str(log),
            "--stop",
            "halt",
            "--joints",
            "l,r",
            "--time",
            "t",
            "--out",
            str(tmp_path / "result"),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    assert "1/1 measured" in result.stdout and "too_few_runs" in result.stdout


def test_empty_ledger_and_invalid_options(tmp_path):
    log = tmp_path / "none.csv"
    log.write_text("time_s,q_axis\n0,0\n.005,0\n")
    args = ["analyze", str(log), "--out", str(tmp_path / "empty")]
    assert main([*args, "--coverage", "1.1"]) == 2
    assert main(args) == 3
    assert (tmp_path / "empty" / "events.csv").read_text().startswith("run,time_s,status")


def test_user_labels_cannot_end_script_or_create_formulas(tmp_path):
    log = tmp_path / "input.csv"
    tag = "</script><script>alert(123)</script>"
    log.write_text(
        "run,mode,time_s,q_axis,stop\n"
        + "\n".join(f"=7+7,{tag},{i / 100},{min(0.24, i / 100)},{int(i == 15)}" for i in range(51))
    )
    assert main(["analyze", str(log), "--out", str(tmp_path)]) == 0
    assert tag not in (tmp_path / "report.html").read_text()
    assert "'=7+7" in (tmp_path / "events.csv").read_text()


def test_protect_log_with_output_name(tmp_path):
    log = tmp_path / "events.csv"
    content = "time_s,q_a\n0,0\n1,1\n"
    log.write_text(content)
    assert main(["analyze", str(log), "--out", str(tmp_path)]) == 2
    assert log.read_text() == content

"""Analyze the synthetic files produced by 'stopfit demo' without using the CLI."""

import argparse
from pathlib import Path

from stopfit import analyze, compare, fit, read_csv, scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    history = analyze(read_csv(directory / "stops.csv"))
    print(f"Resolved {len(history.measured)} of {len(history.events)} requests")
    model = fit(history)
    estimates = scan(model, read_csv(directory / "path.csv"))
    eligible = [r for r in estimates if r["status"] == "estimated"]
    print(f"Estimated {len(eligible)} of {len(estimates)} sampled states")
    if eligible:
        peak = max(eligible, key=lambda r: r["peak_mm"])
        print(
            f"Largest supported point estimate = {peak['peak_mm']:.2f} mm at {peak['time_s']:.4f} s"
        )
    latest = analyze(read_csv(directory / "later.csv"))
    _, diagnosis = compare(history, latest)
    print(diagnosis.describe())


if __name__ == "__main__":
    main()

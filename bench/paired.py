"""Timing and gain sensitivity on two public ALOHA tasks with known injected changes."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate

from stopfit import ReplayLimits, compare_replays

CABINET = (
    "aloha_mobile_cabinet",
    "7a752b39f7e69de7e38aee485a6bab07528a061a",
    9_040_158,
    "a3409d3282b2cf9a94d32b301756fbd15dca5862cc1c32973c7316dd8853c57a",
    85,
    1500,
)
COFFEE = (
    "aloha_static_coffee",
    "b144896feb1f37398a862927b22cd3abdf005a6b",
    3_328_560,
    "ed62be90cd794f6672b26485be2b01af47409ba4cd31042fe261ddc79090bcc1",
    50,
    1100,
)
AXES = (*range(6), *range(7, 13))
LIMITS = ReplayLimits()
BOUND = 6  # ±120 ms at 50 Hz
TUNE = 15
SEED = 31977


def load(path: Path | None, tmp: Path, source):
    dataset, rev, size, digest, runs, samples = source
    if path is None:
        path = tmp / f"{dataset}.parquet"
        url = f"https://huggingface.co/datasets/lerobot/{dataset}/resolve/{rev}/data/chunk-000/file-000.parquet"
        with urllib.request.urlopen(url, timeout=90) as response:
            path.write_bytes(response.read(size + 1))
    if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected ALOHA file, check revision and SHA-256")
    table = pq.read_table(
        path, columns=["episode_index", "timestamp", "observation.state", "action"]
    )
    ids = table["episode_index"].to_numpy().reshape(runs, samples)
    if not np.all(ids == np.arange(runs)[:, None]):
        raise ValueError("unexpected episode boundaries")
    t = table["timestamp"].to_numpy().astype(float).reshape(runs, samples)
    q, u = (
        np.asarray(table[name].to_pylist()).reshape(runs, samples, 14)[:, :, AXES]
        for name in ("observation.state", "action")
    )
    return t, q, u, path


def replay(data, episode, j, disturbance, boundary=False):
    times, q, u, _ = data
    t = times[episode]
    state, target = q[episode, :, j], u[episode, :, j]
    lo, center, hi = np.percentile(state, [5, 50, 95])
    span = hi - lo
    x = (state - center) / span
    command = (target - center) / span
    transfer = len(times) == 50
    rng = np.random.default_rng([SEED + int(transfer) + int(boundary), episode, j])
    # Exactly half of axes have timing changes. Balance gain and offset confounders.
    case = (j + episode) % 6
    shift = rng.uniform(25, 65) * rng.choice([-1, 1]) if case >= 3 else 0.0
    if boundary:
        shift = rng.uniform(15, 25) * rng.choice([-1, 1])
    gain = rng.choice([-8.0, 8.0]) if case % 3 == 1 else 0.0
    bias = rng.choice([-0.02, 0.02]) if case % 3 == 2 else 0.0
    y = np.interp(t - shift * 0.001, t, x) * (1 + gain / 100) + bias
    before = x + rng.normal(0, 0.001, len(x))
    after = y + rng.normal(0, 0.001, len(x))
    if disturbance:
        first = rng.integers(50, len(x) - 80)
        after[first : first + 30] += 0.10 * rng.choice([-1, 1])
    return t, command, before, after, shift, gain


def ncc(x, y, lo, hi):
    """Fixed overlap zero-mean normalized correlation with parabolic peak refinement."""
    a = x[lo - BOUND : hi + BOUND]
    b = y[lo:hi] - y[lo:hi].mean()
    n = len(b)
    total = np.r_[0, np.cumsum(a)]
    square = np.r_[0, np.cumsum(a * a)]
    norm = square[n:] - square[:-n] - (total[n:] - total[:-n]) ** 2 / n
    score = correlate(a, b, mode="valid", method="direct") / np.sqrt(
        np.maximum(norm * (b @ b), 1e-24)
    )
    i = int(score.argmax())
    peak = float(i)
    if 0 < i < 2 * BOUND:
        left, middle, right = score[i - 1 : i + 2]
        curve = 2 * middle - left - right
        if curve > 0:
            peak += 0.5 * (right - left) / curve
    return (BOUND - peak) * 20.0


def xcorr(item, config):
    t, _, old, new, _, _ = item
    sigma, difference, sections = config
    x, y = old, new
    if sigma:
        x, y = gaussian_filter1d(x, sigma), gaussian_filter1d(y, sigma)
    if difference:
        x, y = np.diff(x), np.diff(y)
    edges = np.linspace(BOUND, len(x) - BOUND, sections + 1, dtype=int)
    d = float(np.median([ncc(x, y, edges[k], edges[k + 1]) for k in range(sections)]))
    aligned = np.interp(t - d * 0.001, t, old)
    # Give this baseline gain compensation as well. Use the same median-of-blocks rule.
    slopes = []
    for k in range(sections):
        sl = slice(edges[k], edges[k + 1])
        a = aligned[sl] - aligned[sl].mean()
        slopes.append(float((a @ new[sl]) / max(a @ a, 1e-20)))
    return d, (float(np.median(slopes)) - 1) * 100


def rmse_score(item, paired):
    _, cmd, old, new, _, _ = item
    if paired:
        return np.sqrt(np.mean((new - old) ** 2))
    return abs(np.sqrt(np.mean((new - cmd) ** 2)) - np.sqrt(np.mean((old - cmd) ** 2)))


def calibrate(data):
    cases = [replay(data, i, j, d) for i in range(TUNE) for j in range(12) for d in (False, True)]
    thresholds = {}
    labels = np.array([abs(r[4]) > LIMITS.delay_ms for r in cases])
    for key, paired in [("tracking_rmse", False), ("paired_rmse", True)]:
        values = np.array([rmse_score(r, paired) for r in cases])
        # Tune one decision threshold for best training accuracy on balanced labels.
        candidates = np.r_[0.0, np.unique(values)]
        ix = np.argmax(((values[None, :] > candidates[:, None]) == labels).mean(axis=1))
        thresholds[key] = float(candidates[ix])
    configs = list(itertools.product((0, 1, 3, 5), (False, True), (1, 3, 5)))
    mae = {config: np.mean([abs(xcorr(r, config)[0] - r[4]) for r in cases]) for config in configs}
    global_best = min((c for c in configs if c[-1] == 1), key=lambda c: mae[c])
    best = min(configs, key=lambda c: mae[c])
    return thresholds, {"global_ncc": global_best, "tuned_ncc": best}


def summarize(records):
    measured = [r for r in records if r[1] is not None]
    hits = sum(int(r[0] and r[1]) for r in measured)
    fp = sum(int(not r[0] and r[1]) for r in measured)
    negatives = sum(int(not r[0]) for r in records)
    result = {
        "accepted": len(measured),
        "positive": len(records) - negatives,
        "negative": negatives,
        "hits": hits,
        "false_alarms": fp,
        "correct": sum(int(r[0] == r[1]) for r in measured),
    }
    if measured and measured[0][2] is not None:
        for key, column in [("ms", 2), ("gain_pp", 3)]:
            error = np.asarray([r[column] for r in measured])
            result["mae_" + key] = round(float(error.mean()), 4)
            result["p95_" + key] = round(float(np.quantile(error, 0.95)), 4)
    return result


def measure(items, start):
    # Exercise the actual release entry point, including pairing and schema checks.
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / name for name in ("before.parquet", "after.parquet")]
        t = np.concatenate([i[0] for i in items[::12]])
        groups = np.repeat(np.arange(start, start + len(items) // 12), len(items[0][0]))

        def matrix(column):
            values = np.stack([item[column] for item in items]).reshape(len(items) // 12, 12, -1)
            flat = values.transpose(0, 2, 1).ravel()
            return pa.FixedSizeListArray.from_arrays(pa.array(flat), 12)

        action = matrix(1)
        for j, path in enumerate(paths):
            pq.write_table(
                pa.table(
                    {
                        "timestamp": t,
                        "episode_index": groups,
                        "action": action,
                        "observation.state": matrix(j + 2),
                    }
                ),
                path,
            )
        report = compare_replays(*paths, limits=LIMITS, preview=False)
        return report["rows"]


def evaluate(data, thresholds, configs, disturbance, boundary=False):
    rows = {k: [] for k in (*thresholds, *configs, "stopfit")}
    reasons = Counter()
    start = TUNE if len(data[0]) == 85 else 0
    items = [
        replay(data, i, j, disturbance, boundary)
        for i in range(start, len(data[0]))
        for j in range(12)
    ]
    results = measure(items, start)
    for item, r in zip(items, results, strict=True):
        _, _, _, _, d, g = item
        truth = abs(d) > LIMITS.delay_ms
        for key in thresholds:
            score = rmse_score(item, key == "paired_rmse")
            rows[key].append((truth, score > thresholds[key], None, None))
        for key, config in configs.items():
            delay, gain = xcorr(item, config)
            rows[key].append((truth, abs(delay) > LIMITS.delay_ms, abs(d - delay), abs(g - gain)))
        if r["reason"]:
            reasons[r["reason"]] += 1
            rows["stopfit"].append((truth, None, None, None))
        else:
            delay, gain = r["delay_ms"], r["gain_pct"]
            rows["stopfit"].append(
                (truth, "delay_ms" in r["exceeded"], abs(d - delay), abs(g - gain))
            )
    ok = [row[1] is not None for row in rows["stopfit"]]
    return {
        "all": {k: summarize(v) for k, v in rows.items()},
        "same_subset": {
            k: summarize([r for good, r in zip(ok, v, strict=True) if good])
            for k, v in rows.items()
        },
        "withheld": dict(reasons),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cabinet", type=Path)
    p.add_argument("--coffee", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cabinet = load(args.cabinet, Path(tmp), CABINET)
        coffee = load(args.coffee, Path(tmp), COFFEE)
        thresholds, configs = calibrate(cabinet)
        result = {
            "versions": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pyarrow": pa.__version__,
            },
            "seed": SEED,
            "rmse_thresholds": thresholds,
            "ncc_settings": configs,
        }
        for label, recording in [("cabinet", cabinet), ("coffee", coffee)]:
            same = compare_replays(recording[3], recording[3], axes=AXES, preview=False)
            result[label] = {
                "unchanged": same["counts"],
                "independent_noise": evaluate(recording, thresholds, configs, False),
                "local_disturbance": evaluate(recording, thresholds, configs, True),
            }
        result["coffee"]["near_threshold"] = evaluate(coffee, thresholds, configs, True, True)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            print(text, file=f)
    print(text)


if __name__ == "__main__":
    main()

"""Check exact 400 ms command holds on three complete public LeRobot tables."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from stopfit.holds import measure_holds, save_holds


@dataclass(frozen=True)
class Source:
    name: str
    dataset: str
    revision: str
    size: int
    digest: str


SOURCES = (
    Source(
        "so101",
        "svla_so101_pickplace",
        "f641879e22172be7e8161d5e6c1503c2d2feb657",
        369943,
        "579ad57e2454359fa9f2c0e83525991bd2e0305b7b2914d0b1181da3c6ad9949",
    ),
    Source(
        "aloha",
        "aloha_mobile_cabinet",
        "7a752b39f7e69de7e38aee485a6bab07528a061a",
        9040158,
        "a3409d3282b2cf9a94d32b301756fbd15dca5862cc1c32973c7316dd8853c57a",
    ),
    Source(
        "coffee",
        "aloha_static_coffee",
        "b144896feb1f37398a862927b22cd3abdf005a6b",
        3328560,
        "ed62be90cd794f6672b26485be2b01af47409ba4cd31042fe261ddc79090bcc1",
    ),
)
LEFT, RIGHT = tuple(range(6)), tuple(range(7, 13))


def shard(src: Source, local: Path | None, tmp: Path) -> Path:
    path = (local or tmp) / f"{src.name}.parquet"
    if local is None:
        url = (
            f"https://huggingface.co/datasets/lerobot/{src.dataset}/resolve/"
            f"{src.revision}/data/chunk-000/file-000.parquet"
        )
        with urllib.request.urlopen(url, timeout=90) as response:
            path.write_bytes(response.read(src.size + 1))
    if (
        path.stat().st_size != src.size
        or hashlib.sha256(path.read_bytes()).hexdigest() != src.digest
    ):
        raise ValueError(f"Unexpected data for {src.name}, check the revision and SHA-256")
    return path


def longest_ms(table, axes: tuple[int, ...]) -> float:
    """Upper bound on a candidate span before the gap and minimum sample checks."""
    episode = table["episode_index"].to_numpy()
    time_s = table["timestamp"].to_numpy().astype(float)
    action = np.asarray(table["action"].to_pylist())[:, axes]
    boundary = episode[1:] != episode[:-1]
    changed = np.any(action[1:] != action[:-1], axis=1)
    # A new episode ends the previous plateau. Its initial value cannot start one.
    starts = np.flatnonzero(changed | boundary) + 1
    ends = np.r_[starts[1:], len(episode)] - 1
    spans = time_s[ends] - time_s[starts]
    return 1000 * float(spans[~boundary[starts - 1]].max(initial=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="directory of so101, aloha and coffee .parquet")
    parser.add_argument("--out", type=Path, help="optional directory for offline reports")
    opts = parser.parse_args()
    print("dataset       runs    rows  longest_ms   all   end  resumed  flat   peak")
    with tempfile.TemporaryDirectory() as tmp:
        for src in SOURCES:
            path = shard(src, opts.local, Path(tmp))
            table = pq.read_table(path, columns=["episode_index", "timestamp", "action"])
            groups = (
                {"arm": tuple(range(5))}
                if src.name == "so101"
                else {"both": LEFT + RIGHT, "left": LEFT, "right": RIGHT}
            )
            for label, axes in groups.items():
                name = f"{src.name}-{label}"
                report = measure_holds(path, axes=axes, window=0.4)
                events = report["events"]
                end = sum(e["terminal"] for e in events)
                flat = sum(e["flat_state"] for e in events)
                peak = f"{events[0]['peak']:.6f}" if events else "n/a"
                print(
                    f"{name:13} {report['runs']:4} {report['rows']:7} {longest_ms(table, axes):11.0f}"
                    f" {len(events):5} {end:5} {len(events) - end:8} {flat:5}   {peak}"
                )
                for e in events:
                    if not e["terminal"]:
                        print(
                            f"  run {e['run']}, hold onset {e['time_s']:.3f} s,"
                            f" peak {e['peak']:.6f}, command changed later"
                        )
                if opts.out:
                    save_holds(report, opts.out / name)
    print("Peaks are in each table's recorded units. No stop requests inferred.")


if __name__ == "__main__":
    main()

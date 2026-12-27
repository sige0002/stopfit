"""Replay Anvil Robotics' 250 OpenArm demonstrations, without downloading video.

Use --parquet for an already-downloaded copy of the exact same shard.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from stopfit.holds import measure_holds, save_holds

DATASET = "anvil-robotics/openarm-pick-and-place-ikea-red-block"
REVISION = "1e79c38034872b73e29fc033654d0bb21705a879"
URL = (
    f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/chunk-000/file-000.parquet"
)
SIZE = 9_206_412
DIGEST = "e039432c69a0fabfee5c8f068d9ea32e9ed85d7bd1e1a9dfe4a05c9ea7743453"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=Path("openarm"), type=Path)
    parser.add_argument("--parquet", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        source = args.parquet
        if not source:
            print(f"Downloading one public 9.2 MB Parquet file from {DATASET}")
            source = Path(tmp) / "sample.parquet"
            with urllib.request.urlopen(URL, timeout=60) as response:
                source.write_bytes(response.read(SIZE + 1))
        if (
            source.stat().st_size != SIZE
            or hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST
        ):
            raise SystemExit("Unexpected file. Check the pinned revision and SHA-256.")
        # Column 0 is the gripper. Keep only the seven arm position channels.
        report = measure_holds(source, axes=range(1, 8), window=0.4)
    save_holds(report, args.out)
    print(f"{report['rows']} rows from {report['runs']} demonstrations")
    print("Group              windows      median        p95         max")
    for name, terminal in [("All", None), ("Through run end", True), ("Resumed", False)]:
        events = [e for e in report["events"] if terminal is None or e["terminal"] == terminal]
        peaks = [e["peak"] for e in events]
        median, p95 = np.quantile(peaks, (0.5, 0.95))
        print(f"{name:17} {len(peaks):8} {median:11.6f} {p95:10.6f} {max(peaks):11.6f}")
    print("Values in recorded joint units. These are command plateaus, not labeled brake events.")
    print(args.out / "index.html")


if __name__ == "__main__":
    main()

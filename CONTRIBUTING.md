# Contributing to Stopfit

Use an isolated Python environment. From the root of a checkout, install the test utilities and optional Parquet and ROS 2 readers.

```sh
python -m pip install -e '.[dev,parquet,ros]'
pytest -q --cov=stopfit --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
stopfit diff --demo --out fixture
stopfit diff fixture/before.csv fixture/before.csv --out unchanged
stopfit demo --out demo
python examples/replay.py demo
```

For a measurement change, include a small trajectory with an independent answer. For a prediction change, keep fitting, calibration and evaluation recordings separate. Report refusals and failed cases alongside errors. The [replay benchmark](docs/replay-benchmark.md) and [simulation benchmarks](docs/evidence.md) are optional and have separate dependencies.

If you report an issue, include the command, Python and package versions, and a minimal anonymized sample with units. A synthetic trajectory that reproduces the issue is ideal. Reports embed positions, timestamps and labels. Check for sensitive data before sharing them.

Keep all analysis offline. A contribution should preserve the distinction between commanded holds, observed pauses, timestamped requests and predictions.

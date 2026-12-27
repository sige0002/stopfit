# Contributing to Stopfit

Use an isolated Python environment. From the root of a checkout, install the test utilities and optional Parquet reader.

```sh
python -m pip install -e '.[dev,parquet]'
pytest -q --cov=stopfit --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
stopfit demo --out demo
python examples/replay.py demo
```

For a measurement change, include a small trajectory with an independent answer. For a prediction change, keep fitting, calibration and evaluation recordings separate. Report refusals and failed cases alongside errors. The [simulation benchmarks](docs/evidence.md) are optional and have separate dependencies.

If you report an issue, include the command, Python and package versions, and a minimal anonymized sample with units. A synthetic trajectory that reproduces the issue is ideal. Reports embed positions, timestamps and labels. Check for sensitive data before sharing them.

Keep all analysis offline. A contribution should preserve the distinction between commanded holds, observed pauses, timestamped requests and predictions.

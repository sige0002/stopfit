# Compare two replays of the same command

A larger position error can mean a later response, a change in amplitude or a different target. A smaller error can hide a new lag. For a repeated motion, `stopfit diff` checks the command streams first. It then estimates how the **second measured response** differs from the first on each joint.

Use this with controller test recordings, a saved simulation replay or a deterministic policy output replay. If a live policy chose different actions, this comparison will usually withhold its estimates. For independent motions with recorded stop requests, see [stopfit compare](method.md#checking-a-new-batch).

## Start with the synthetic fixture

```sh
python -m pip install .
stopfit diff --demo --out fixture
stopfit diff fixture/before.csv fixture/before.csv --out unchanged
stopfit diff fixture/before.csv fixture/after.csv --out changed
```

The final command deliberately exits with code 3. In `changed/report.html`, select **right_elbow**. The second trace gets closer to the desired amplitude but arrives 40 ms later. Switch to **Tracking error** and then **Fit residual**. The former uses the recorded command. The latter removes the fitted delay, gain and offset from the comparison. The wrist on the left arm changes timing during the replay. Select each of its three segments to see why one number would mislead.

## Recordings

Use unwrapped positions, consistent units and the same joint order in both files. The time origin is each run's first sample. Include matching pre-roll and post-roll and replay a motion with distinct changes of direction across the record. A constant speed can make time shift indistinguishable from offset. Pauses and repeated identical cycles may also leave too little information.

### CSV

Use UTF-8 with headers. For each measured `q_NAME` include its reference `cmd_NAME`. Time is in seconds. The optional `run` column pairs trials by ID even if the file orders differ. Rows of a run must form a single block with strictly increasing timestamps. Without a run column the whole file becomes run 0.

```csv
time_s,run,cmd_base,q_base,cmd_elbow,q_elbow
0.00,sweep-1,0.60,0.58,-0.41,-0.44
0.01,sweep-1,0.61,0.59,-0.40,-0.43
0.02,sweep-1,0.62,0.60,-0.39,-0.42
```

This excerpt shows the layout. A fit needs at least 96 samples after trimming the search radius from each end.

### ROS 2

The [joint trajectory controller](https://control.ros.org/rolling/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html) publishes [JointTrajectoryControllerState](https://github.com/ros-controls/control_msgs/blob/master/control_msgs/msg/JointTrajectoryControllerState.msg). The [optional reader](https://ternaris.gitlab.io/rosbags/topics/highlevel.html) accepts a bag folder with `metadata.yaml`, a single `.db3` file or a single `.mcap` file. Use trusted bags containing embedded message definitions. Use the complete folder for a recording split across files.

```sh
python -m pip install '.[ros]'
stopfit diff logs/before logs/after --topic /arm_controller/controller_state --out release
```

- With one controller state topic, `--topic` is optional. If there are several, specify one and check the others separately. One bag represents one run. CSV and LeRobot also support multiple runs.
- Time comes from the controller header stamp. Both position vectors come from that same message. The reader uses `reference.positions` and `feedback.positions` or the legacy pair `desired.positions` and `actual.positions`. It requires unique, stable joint names and increasing header stamps.
- If the bag lacks message definitions, export the controller header, targets and measurements to CSV with your ROS environment. For a bag containing multiple controllers, only the chosen topic participates in target matching.
- Tests generate both storage formats with [synthetic controller messages](../tests/test_ros.py). This reader has no live ROS connection. A controller reference can include interpolation or rate limits, so check what point in your control path it represents.

### LeRobot

```sh
python -m pip install '.[parquet]'
stopfit diff baseline.parquet candidate.parquet --axes 0,1,2,3,4 --out release
```

Pass a local dataset root containing `data/**/*.parquet` or a single shard. `episode_index` is the run ID, `timestamp` is in seconds, `action` supplies position targets and `observation.state` supplies measured positions. Use same-length vectors with matching order and units. Verify the schema first. The reader cannot infer whether the data are positions, deltas or velocities.

## Use it in a test

```python
from stopfit import ReplayLimits, compare_replays

report = compare_replays(
    "fixture/before.csv",
    "fixture/after.csv",
    limits=ReplayLimits(delay_ms=20, gain_pct=5),
    preview=False,
)
for row in report["rows"]:
    print(row["axis"], row["status"], row["reason"] or row["exceeded"])
assert report["status"] == "exceeded"
```

Pass `axes=[0, 2]` or `topic="/arm_controller/controller_state"` if needed. Results are JSON-compatible. Set `preview=False` to omit the chart samples. Input tables are read into memory.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--delay-ms` | 20 | Maximum absolute timing change. Positive means later in the second recording. |
| `--gain-pct` | 5 | Maximum absolute percentage change in response amplitude |
| `--bias-pct` | 5 | Maximum absolute change at the reference median, as a percentage of reference span |
| `--residual-pct` | 5 | Maximum untrimmed RMS after alignment, as a percentage of reference span |
| `--search-ms` | 120 | Search radius for a signed shift. Set above the timing tolerance. |
| `--interpolation` | `linear` | How to sample the earlier measured position between timestamps. Use `cubic` only for smooth motion. |
| `--command-tol` | 0.000001 | Maximum absolute difference between input commands, in recorded units |
| `--axes` | all | Zero-based indices to score. Matching uses all command channels. |

These numerical defaults are examples. Choose tolerances using repeated runs on an unchanged system and your application's requirements. The CLI writes `diff.csv` per run and axis, `diff.json` with segment estimates and a self-contained `report.html` to a fresh output location. The report contains your data. The chart preview keeps at most 242 points including a largest residual. Use source logs to inspect short events.

| Status | Exit | Interpretation |
| --- | ---: | --- |
| `within` | 0 | Every selected row is supported and within tolerance. |
| `exceeded` | 3 | At least one supported row exceeded a tolerance. Other rows may also be incomplete. |
| `incomplete` | 3 | Some rows lack a defensible estimate and no supported row exceeded a tolerance. |
| Input or output error | 2 | Review the message and input schema. |

`--demo` returns 0 on generation. A row without an estimate has a reason and omits the global timing and gain fields. Check individual segment values only as diagnostics.

## Choosing position interpolation

Linear interpolation can flatten a fast, smooth oscillation between samples. Fitting the later recording to that flattened reference can inflate the estimated gain, masking a real drop in amplitude. The effect is strongest near a half-sample shift.

For smooth, well-sampled position measurements, compare the default with a local cubic through four neighboring reference samples. Both modes require only NumPy for CSV.

```sh
stopfit diff before.csv after.csv --out linear
stopfit diff before.csv after.csv --interpolation cubic --out cubic
```

In Python, pass `interpolation="cubic"` to `compare_replays`. The selection applies to measured positions throughout the search, segment fits and residual calculation. Command matching still uses linear interpolation. The HTML and JSON reports record the selected method.

In a [synthetic test](../tests/test_paired.py) sampled at 50 Hz, the position combines a 6 Hz sine with a smaller 0.73 Hz component. The second recording starts responding 10 ms later. With unchanged amplitude, linear interpolation gives about +6.32% gain change and cubic gives +0.62%. With an 8% amplitude reduction, the estimates are −2.18% and −7.43%. Both decisions at the default 5% limit reverse. These numbers describe this smooth signal only. The [ALOHA benchmark](replay-benchmark.md) uses linear interpolation for both injection and estimation.

Cubic interpolation can overshoot around steps or amplify noise. Avoid it for zero-order-held measurements, impacts and heavily quantized signals. Neither method recovers missing samples or resolves aliasing. If the decision changes with interpolation, check the recording bandwidth and repeat at a higher sample rate before relying on the result. Select a method on representative controls before using it in CI.

The decision describes the whole interior of the replay. A 28 ms change confined to the final third can pass at 50 Hz because the segment agreement limit is 30 ms. Inspect segment estimates and peak residuals separately. Changes confined to the excluded ends can also escape the residual check.

## Method and failure cases

1. Pair runs and verify durations, clocks and targets. Compare the command at both sets of timestamps by linear interpolation. This catches a pulse present only on the faster clock. Use `--command-tol` for known quantization or resampling error. A large tolerance can conceal real changes.
2. Drop one search radius at each end to use the same samples across candidate shifts. Let **m** be the median of the earlier measured positions in this interval and **s** their 95th percentile minus their 5th percentile. Compare responses using
   `after(t) ≈ m + b·s + g·(before(t − d) − m)`.
   The reported values are `delay_ms = 1000d`, `gain_pct = 100(g−1)` and `bias_pct = 100b`.
3. For alignment, apply a centered five-sample binomial filter to both traces. Search positive and negative shifts, fitting a line for each candidate. Refit on the 92% smallest absolute residuals to reduce the influence of short disturbances. Refine local minima three times. A grid evaluation uses at most 4,096 evenly spaced observations. Test the full replay and three contiguous parts.
4. Require a unique interior solution, at least two supported parts and agreement between their timing and gain estimates and the whole replay. Refine the global result with two robust weighted least-squares updates using a centered velocity estimate. The weights taper to zero beyond 4.685 robust standard deviations. The [source](../src/stopfit/paired.py) defines the exact numerical rules.
5. Compute the final residual RMS, peak residual and both command tracking RMSEs using **all original measurements in the common interior**. The earlier trace is interpolated at the later timestamps. The release decision uses RMS. A brief large error can escape it, so inspect `peak_residual_pct` separately. The auxiliary `fit_pct` is the trimmed search score before the final refinement.

| Reason | Check |
| --- | --- |
| `missing_before`, `missing_after` | One run ID exists in only one file. |
| `command_changed` | Compare the chosen trajectory, speed scaling, start boundary and complete target vectors. |
| `sample_gap`, `duration_changed`, `rate_changed` | A gap exceeds 2.5 median sampling periods, durations differ by more than half the slower period, or rates differ by more than a factor of two. |
| `uneven_reference_clock` | Cubic interpolation withheld because a reference interval is shorter than half the median period. Check for clustered timestamps. |
| `short_record`, `coarse_clock` | Need 96 interior samples and at least two slower-clock periods in the search radius. |
| `weak_tracking`, `little_motion` | Check sign, pairing, frozen data and movement. The reference response must correlate at least 0.5 with its command. |
| `ambiguous`, `search_boundary` | A flat fit, competing shifts or a search limit prevents a unique estimate. |
| `incompatible_response` | A positive gain between 0.2 and 5 and a trimmed error below 20% of the later signal's standard deviation are required. |
| `limited_support`, `variable_response` | Fewer than two parts are supported, or a supported part differs by more than 8 gain percentage points or the larger of 15 ms and 1.5 sampling periods. |

**A timing change has several possible causes.** In [a reproducible counterexample](../tests/test_paired.py), passing the second measurement through a first-order low-pass filter at 200 Hz introduces about 43.86 ms of apparent delay without any change to transport. Dynamics, saturation, contact, temperature, payload and logging clocks can all affect the alignment. A single shift cannot describe arbitrary frequency-dependent dynamics. The segment checks are heuristics, with no confidence bounds or safety interpretation.

[Read the ALOHA benchmark](replay-benchmark.md) · [Return to Stopfit](../README.md)

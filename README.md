# Stopfit

**Did a controller update make one joint respond later?** Compare two recordings of the same motion. Stopfit checks the commands match, estimates timing and gain changes per joint, and returns a CI exit code. It runs offline on CSV, ROS 2 bags and LeRobot tables.

In the synthetic demo, right-elbow tracking error **fell 41%** while the response moved **40 ms later**. The new controller reached more of the requested amplitude. Overall error hid the timing change.

```sh
uvx --from git+https://github.com/sige0002/stopfit.git stopfit diff --demo
```

Open `stopfit-diff/report.html` or [download the demo ZIP](https://github.com/sige0002/stopfit/raw/main/docs/replay-demo.zip) and open `report.html` without installing Python. Select **left_wrist** to see why Stopfit withholds one estimate.

![Paired replay showing 40 milliseconds more delay and 25 percent greater gain despite lower tracking error](docs/replay-diff.png)

## Why compare both responses?

On [50 public ALOHA coffee recordings with injected timing and gain changes](docs/replay-benchmark.md), a brief disturbance made alignment harder. Across the same 576 comparisons, mean timing error was **0.124 ms** for Stopfit and **0.423 ms** for tuned, five-block normalized cross-correlation. Stopfit withheld 24 of 600 estimates. Cross-correlation answered all 600 and classified every timing change correctly on that test.

In a harder test near a 20 ms threshold, Stopfit made **6 timing mistakes versus 19** on the same 568 comparisons. It withheld 32 others. These numbers measure recovery of synthetic changes to logged signals. They cannot establish hardware latency or timing resolution.

## Check your own replays

From a checkout, use Python 3.10 or newer. CSV needs only NumPy. Supply time in seconds, recorded position targets and measured positions in matching units. For example, `time_s,cmd_elbow,q_elbow`. Match repeated runs with the same optional `run` IDs.

```sh
python -m pip install .
stopfit diff before.csv after.csv --delay-ms 20 --gain-pct 5 --out release
```

For smooth position recordings, a shift between sample times can bias the estimated gain. Try [`--interpolation cubic`](docs/replay-diff.md#choosing-position-interpolation) to check the effect. The default is linear. Avoid cubic interpolation for step-like measurements.

For a ROS 2 controller, read a bag directory, MCAP or SQLite3 recording directly. Use a bag with embedded message definitions. The optional reader works without a ROS installation.

```sh
python -m pip install '.[ros]'
stopfit diff prior.mcap candidate.mcap --topic /arm_controller/controller_state
```

For LeRobot tables containing repeated position commands, use `python -m pip install '.[parquet]'` and pass Parquet paths. **Two independent demonstrations of the same task generally have different commands.** Use the [other workflows](#use-the-evidence-you-have) for those logs.

- **0** means each selected comparison was within the specified tolerances. The synthetic demo returns 0 after generating its example.
- **3** means a tolerance was exceeded or the comparison was incomplete. Look for a changed target, ambiguous motion or inconsistent segments.
- **2** means the input, options or output failed.

The report includes the measured signals, timing by segment, tracking errors and fit residuals. The default tolerances are examples. Use `diff.json` or `diff.csv` to inspect each decision.

[Replay guide and Python API](docs/replay-diff.md) · [Reproduce the comparison](docs/replay-benchmark.md) · [Real OpenArm data](docs/field-openarm.md)

## Use the evidence you have

| Available recordings | Start here | What you learn |
| --- | --- | --- |
| Same command sequence before and after a change | `stopfit diff old.csv new.csv --out release` | Per-axis timing, gain, bias, residual and reasons to withhold a result |
| Time and measured position | `stopfit analyze motion.csv --out pauses` | Natural pauses, speed peaks and motion into each pause |
| Command and position | `stopfit holds run.csv --out drift` | How much the state changed during flat command windows, including windows followed by new commands |
| Position and stop-request timestamps | `stopfit analyze stops.csv --out measured` | Time to sustained low motion, peak and final offsets, fitted delay and deceleration for simple ramps |
| Many labelled runs and a new path | `stopfit scan stops.csv path.csv --out replay` | Estimated response at supported states, calibrated ranges and reasons for abstaining |
| Historical and later labelled batches | `stopfit compare before.csv after.csv --out change` | Evidence that later responses are longer or larger than expected at comparable states |

**Unlabelled observations stay separate from stop requests.** Neither a flat command nor a natural pause tells you how a robot will respond to a watchdog trip.

### Find the motion that end-of-episode checks miss

For a local LeRobot Parquet shard, run the scanner directly with `uv`.

```sh
uvx --with pyarrow --from git+https://github.com/sige0002/stopfit.git stopfit holds recording.parquet --out drift
```

In [250 real OpenArm demonstrations](docs/field-openarm.md), Stopfit found **267** command plateaus lasting at least 400 ms. Commands resumed after 17 of them, including the window with the largest observed joint change. Checking only the end of each demonstration would have missed those 17 windows.

On [three additional recordings](docs/cross-robot.md), the same 400 ms rule found two more SO-101 windows that ended before the episode did. Neither ALOHA task had a qualifying two-arm hold.

For CSV, use `time_s,run,q_base,cmd_base,...` with matching joint names. The run identifier is optional. To read a LeRobot Parquet recording, install the optional parser from the checkout.

```sh
python -m pip install '.[parquet]'
stopfit holds recording.parquet --out drift
```

Reproduce the public example with `python examples/real_openarm.py --out openarm`. It fetches one pinned 9.2 MB Parquet file. Open `openarm/index.html` and select **Resumed**. The dataset contains teleoperation logs without confirmed brake requests.

### Measure a labelled stop

The smallest format is `time_s,q_elbow,stop`. Times use seconds, joint positions use unwrapped radians, and a rising edge in `stop` marks the request. Optional columns include a measured XYZ point in metres, more joints, run IDs, stop mode and payload.

```sh
stopfit analyze examples/request.csv --out measured
```

The [sample](examples/request.csv) contains one synthetic request. The joint moves another **0.140 rad**. Low motion starts after **240 ms**, confirmed after **340 ms**. The simple ramp fit recovers a 40 ms delay and 5 rad/s² deceleration. One request supports measurement only. Prediction needs repeated, comparable, separately identified runs.

### Compare separate batches of labelled stop requests

Different command sequences need another comparison. With labelled requests, a slower policy can hide a worse stop. In a [simulation](docs/evidence.md#when-the-raw-median-gets-better), median response time improved from 260 to 236 ms despite 35 ms of extra delay. Stopfit flagged the change after accounting for the entry state.

The stop-analysis demo includes both a trajectory scan and a separate batch with **80 ms of added delay**. [Download the offline example](https://github.com/sige0002/stopfit/raw/main/docs/demo.zip) or generate the recordings locally.

```sh
stopfit demo
stopfit compare stopfit-demo/stops.csv stopfit-demo/later.csv --out change
```

Expect exit code **3** and `Comparison: shift`. The report identifies 45 supported requests and three outside the reference ranges. See [the comparison method](docs/method.md#checking-a-new-batch) for how the test handles multiple requests per run.

Open `stopfit-demo/report.html` for the scan. The orange sections have no prediction because the motion lies outside the fitted range or the recent history is too short.

![Stopfit shows motion after labelled requests, payload groups and gaps in prediction support on a synthetic two-joint arm](docs/report.png)

## How useful are the stop predictions?

- On [held-out Ruckig trajectories](docs/evidence.md), Stopfit estimated 697 of 720 cases. Mean absolute point error was 2.12 mm, compared with 2.94 mm for a fitted constant-deceleration model per payload and 2.16 mm for polynomial ridge regression. Ridge had slightly lower timing error.
- On [a coupled MuJoCo arm](docs/field-mujoco.md) without payload labels, a tree ensemble had smaller point error. We publish the refusal counts alongside the error numbers.
- A simulated 80 ms delay change broke the prediction bands across **all** tested estimators. A later batch of labelled requests exposed the change. A scan of pre-request states alone could not.

These are simulated stop experiments. The OpenArm example measures observed motion during command plateaus only.

Use [PlotJuggler](https://github.com/PlotJuggler/PlotJuggler) for general log exploration or [Ruckig](https://github.com/pantor/ruckig) to generate a trajectory with known limits. Stopfit compares recorded responses and reports when the evidence is insufficient.

## Limits

Use Stopfit to debug recordings and compare runs. Sampled positions can miss between-sample excursions, frozen telemetry can look like rest, and unobserved conditions can change the result. The fitted lag describes the shape of the motion. It cannot isolate network, drive or sensing latency.

Stopfit does not command hardware, infer a motor's maximum braking capacity, validate a protective stop or establish a safe separation distance. See [assumptions and failure modes](docs/method.md#limits) before interpreting a prediction.

[Input guide](docs/inputs.md) · [Stop model](docs/method.md) · [Python example](examples/replay.py) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

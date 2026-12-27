# Stopfit

**How far did the robot keep moving after the command stopped changing? Did a new controller make it worse?**

Stopfit found **17 motion windows that an end-of-episode check missed** in [250 real OpenArm demonstrations](docs/field-openarm.md). It used the command and position streams alone. No torque curves, drive limits, URDF, GPU or running robot required.

Have labelled requests too? A slower policy can hide a worse stop. In a [simulated controller comparison](docs/evidence.md#when-the-raw-median-gets-better), median response time improved from 260 to 236 ms despite 35 ms of extra delay. Stopfit flagged the change after accounting for the entry state.

[OpenArm replay](docs/field-openarm.md) · [Input format](docs/inputs.md) · [How it works](docs/method.md) · [Comparisons](docs/evidence.md) · [Python example](examples/replay.py)

![Stopfit's local report showing the speed trace, measured point displacement, payload groups and gaps in prediction support on a synthetic two-joint arm](docs/report.png)

## Try it

[Download the demo ZIP](https://github.com/sige0002/stopfit/raw/main/docs/demo.zip), extract `demo.html` and open it in a browser. The synthetic example needs no Python installation.

With [uv](https://docs.astral.sh/uv/), run the synthetic example in an isolated environment.

```sh
uvx --from git+https://github.com/sige0002/stopfit.git stopfit demo
```

Or install from a local checkout with Python 3.10 or later.

```sh
python -m pip install .
stopfit demo
```

Open **`stopfit-demo/report.html`** in a browser. Select an event, click a point in the scatter plot or scrub across the new trajectory. The orange sections have **no prediction**. In this example, 35 samples exceed the fitted speed range and 7 lack enough history. The report runs offline and contains your data.

## Use the evidence you have

| Available recordings | Start here | What you learn |
| --- | --- | --- |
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

### Check a release

The demo also writes a later batch with **80 ms of added delay**. Run this in the directory containing `stopfit-demo`.

```sh
stopfit compare stopfit-demo/stops.csv stopfit-demo/later.csv --out change
```

Expect exit code **3** and `Comparison: shift`. The report identifies 45 supported requests and three outside the reference ranges. See [the comparison method](docs/method.md#checking-a-new-batch) for how the test handles multiple requests per run.

## How useful are the predictions?

- On [held-out Ruckig trajectories](docs/evidence.md), Stopfit estimated 697 of 720 cases. Mean absolute point error was 2.12 mm, compared with 2.94 mm for a fitted constant-deceleration model per payload and 2.16 mm for polynomial ridge regression. Ridge had slightly lower timing error.
- On [a coupled MuJoCo arm](docs/field-mujoco.md) without payload labels, a tree ensemble had smaller point error. We publish the refusal counts alongside the error numbers.
- A simulated 80 ms delay change broke the prediction bands across **all** tested estimators. A later batch of labelled requests exposed the change. A scan of pre-request states alone could not.

These are simulated stop experiments. The OpenArm example measures observed motion during command plateaus only.

Use [PlotJuggler](https://github.com/PlotJuggler/PlotJuggler) for general log exploration or [Ruckig](https://github.com/pantor/ruckig) to generate a trajectory with known limits. Stopfit answers a narrower question about the response that was actually recorded.

## Limits

Use Stopfit to debug recordings and compare runs. Sampled positions can miss between-sample excursions, frozen telemetry can look like rest, and unobserved conditions can change the result. The fitted lag describes the shape of the motion. It cannot isolate network, drive or sensing latency.

Stopfit does not command hardware, infer a motor's maximum braking capacity, validate a protective stop or establish a safe separation distance. See [assumptions and failure modes](docs/method.md#limits) before interpreting a prediction.

[Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

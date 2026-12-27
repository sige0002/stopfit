# Where did the arm keep moving during a flat command?

In 250 OpenArm demonstrations, the recorded arm command stayed constant for at least 400 ms on 267 occasions. On 17 of them, commands later resumed. Looking at the end of each demonstration alone would have missed all 17, including the largest observed motion.

[Anvil Robotics](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block/tree/1e79c38034872b73e29fc033654d0bb21705a879) recorded a single right arm picking up a block with VR teleoperation at 50 Hz. The dataset card identifies position commands and the matching state order. A flat command stream could reflect the operator, the logger, command delivery or another part of the system. **The dataset has no confirmed brake requests.** We use it to find traces worth inspecting, with no fitting of the stop model.

![Local inspector on OpenArm run 118, highlighting motion of the fourth arm joint during the 400 ms window](openarm-holds.png)

## Reproduce the result

From a checkout, install the optional Parquet reader. The [example](../examples/real_openarm.py) downloads one 9.2 MB tabular shard from the pinned revision, verifies its SHA-256 and deletes the temporary copy. It does not download the cameras, contact a robot or upload logs.

```sh
python -m pip install '.[parquet]'
python examples/real_openarm.py --out openarm
```

Open `openarm/index.html`. Select **Resumed**, then **Run 118**. The largest change begins at row 237 of this run, at 4.74 seconds. Click each axis to see its signed change from the onset value. **Run end** shows the windows with no later command changes before recording ended. It cannot tell you how long the command stayed unchanged after that.

| Command after the window | Windows | Median | 95th percentile | Largest |
| --- | ---: | ---: | ---: | ---: |
| All | 267 | 0.009918 | 0.042306 | 0.297932 |
| Unchanged through run end | 250 | 0.008774 | 0.026913 | 0.045396 |
| Changed later | 17 | 0.178531 | 0.275044 | 0.297932 |

The table summarizes the maximum absolute change of any selected state channel, in the original joint units. It excludes the gripper at index 0. Three end windows have no observable change in any selected state. Repeated telemetry can look exactly like rest. The two groups contain different motion phases, so the difference does not identify a causal effect.

## Check your own logs

```sh
stopfit holds recording.parquet --axes 1,2,3,4,5,6,7 --window 0.4 --out check
stopfit holds run.csv --window 0.2 --out another-check
```

- A LeRobot root directory or data shard must have `episode_index`, `timestamp`, `observation.state` and `action`. The full vectors must be in the same order with matching lengths. Only those four columns are read. Check that your action is a position target.
- A CSV needs `time_s` and pairs of `q_NAME` and `cmd_NAME`. An optional `run` column splits the recording. Keep each run in one block in increasing timestamp order.
- Select compatible coordinates with zero-based `--axes`, in state-vector or CSV `q_*` order. A maximum across radians, metres and gripper percentages is not meaningful.
- A candidate starts at the first sample of a new, exactly repeated command vector, after a different value in the same run. The reference must stay identical at recorded samples through the end of the window. Initial plateaus and truncated windows are excluded. At least three samples must lie in the window. Float timestamps allow up to 10 microseconds of rounding tolerance.
- A gap larger than 2.5 times the run's median sample interval excludes the window, including the preceding transition. Override with `--max-gap` in seconds for irregular sample clocks. Gap comparisons allow a rounding tolerance of at most 0.01% of the limit, capped at 10 microseconds. For sparse data inspect `sample_span_s` in the CSV.
- The displacement at sample `j` is `state[j] - state[start]`. Each axis has a separate peak, peak time and signed final change. No interpolation or velocity differentiation is needed. Sub-sample peaks may be larger.
- `index.html` is an offline interactive report. `holds.csv` contains one row per window and axis. `holds.json` also includes compact chart samples and all per-axis extrema. Keep reports private if your input is sensitive. Choose a fresh output directory.
- The command returns 0 when it finds windows, 3 when none qualify and 2 for invalid input. These codes describe data availability only. Use the labeled workflow in the [main guide](../README.md) for actual stop requests.

When a logger continuously dithers position commands, exact plateaus may be absent. Avoid rounding signals just to create events. Use measured pause detection or a recorded event channel instead.

Data credit goes to Anvil Robotics, [OpenArm Pick and Place IKEA Red Block](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block), Apache-2.0. The figure and table show statistics and displacements calculated by Stopfit.

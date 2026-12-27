# When does looking beyond the last hold help?

The [OpenArm example](field-openarm.md) found 17 extra 400 ms holds, including the largest measured change. Running exactly that check on three more complete LeRobot tables gave **two extra windows in SO101 and no qualifying two-arm windows in either ALOHA task**. A flat-command detector needs a stream that actually contains plateaus.

## Compare against checking only the final hold

For each episode, the baseline checks the last new command only if it stays unchanged through the end of the episode for at least 400 ms. Stopfit checks every new command with the same duration, gap and sample requirements. The extra windows are those where the selected commands changed again later in the same episode.

| Recording | Episodes | Samples | Arm axes | Longest span | End only | All windows | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SO101 pick and place | 50 | 11,939 | 5 | 1,267 ms | 39 | 41 | 2 |
| Mobile ALOHA cabinet | 85 | 127,500 | 12 | 180 ms | 0 | 0 | 0 |
| Static ALOHA coffee | 50 | 55,000 | 12 | 60 ms | 0 | 0 | 0 |

Each plateau starts at the first sample after a command change. Equality must hold on **every** chosen axis. Initial plateaus have unknown onset and are excluded. The longest span is the raw time from the first to the last identical sample, rounded to milliseconds before filtering on gaps and sample counts. No commands were rounded or smoothed.

In SO101, the extra windows started in episode 41 at 0.100 s and episode 47 at 0.400 s. The largest absolute change across the five position channels in the first 400 ms was 0.958084 and 0 respectively, in recorded units. The largest peak overall, 1.357285 in episode 25, was already in the end-only set. **14 of 41** windows had exactly flat measured state. A logger repeating old values can look like a stationary arm.

## What if only one arm needs to hold?

Both ALOHA recordings use the same channel order. Repeating the analysis separately for each side changes which command must remain constant. This can reveal a stationary reference on one side while the other arm is active.

| Recording | Side | Longest span | End only | All windows |
| --- | --- | ---: | ---: | ---: |
| Cabinet | Left | 380 ms | 0 | 0 |
| Cabinet | Right | 400 ms | 0 | 1 |
| Coffee | Left | 340 ms | 0 | 0 |
| Coffee | Right | 360 ms | 0 | 0 |

The right-arm window in cabinet episode 44 starts at 27.180 s. Its peak is 0.001534 in recorded units. Treat this as a separate diagnostic. There is no two-arm plateau at that time.

If you see no windows, first check the action representation and the longest exact repetition. If the question concerns movement despite changing commands, [analyze measured positions](inputs.md) for natural pauses. To study a cancellation or watchdog response, log its actual request marker. **None of these counts establishes a stop, a fault or braking performance.**

## Reproduce all rows

From a checkout, the [script](../examples/cross_robot.py) downloads 12.7 MB of tabular data into a temporary directory, checks file sizes and SHA-256 digests, and removes the downloads. It reads no videos. Omit `--out` for the console table alone.

```sh
python -m pip install '.[parquet]'
python examples/cross_robot.py --out cross-robot
```

Open `cross-robot/so101-arm/index.html` and select **Resumed** to inspect the two extra windows. To reuse local copies, pass `--local DIRECTORY` containing the pinned `data/chunk-000/file-000.parquet` from each source under the names below.

| File | Pinned LeRobot dataset | Rate | Selected zero-based channels | License |
| --- | --- | ---: | --- | --- |
| `so101.parquet` | [svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) | 30 Hz | 0–4 | Apache-2.0 |
| `aloha.parquet` | [aloha_mobile_cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) | 50 Hz | 0–5 and 7–12 | Apache-2.0 |
| `coffee.parquet` | [aloha_static_coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) | 50 Hz | 0–5 and 7–12 | MIT |

The SO101 name follows the dataset title. Its metadata lists `so100_follower` as the robot type. Both action and state use the same named position channels. All three selections omit grippers. Units, tasks, sampling rates and logging conventions differ, so compare end-only and full scans **within each recording**.

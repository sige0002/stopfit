# Input and output guide

All commands read local files. Output folders can be new or empty. A conflicting output file stops the command before it can overwrite a report or input. The standalone HTML contains labels and a preview of the motion, so review its contents before sharing it.

For two recordings of the same position commands, see the [replay comparison guide](replay-diff.md) for CSV, ROS 2 and LeRobot inputs. The measurement settings below apply to stop requests and pauses.

## Positions

Use a UTF-8 CSV with column headers. Rows from one recording form a contiguous block. The clock can restart in a different run. Within one run it must increase strictly. An example excerpt follows. A complete stop also needs pre-request history and enough low-motion samples.

```csv
run,time_s,mode,payload_kg,stop,q_left,q_right,x_m,y_m,z_m
session-1,0.185,cancel,0.45,0,0.540,-0.180,0.351,0.005,0.239
session-1,0.190,cancel,0.45,0,0.545,-0.181,0.350,0.006,0.239
session-1,0.195,cancel,0.45,1,0.550,-0.182,0.349,0.007,0.239
session-1,0.200,cancel,0.45,0,0.555,-0.183,0.348,0.008,0.239
```

| Field | Meaning |
| --- | --- |
| `time_s` | Seconds on a single clock. Prefer times relative to run start. |
| `q_*` | Measured rotary joint positions, unwrapped radians, in file order. Any number of joints. |
| `x_m,y_m,z_m` | One observed 3D point in a consistent frame, metres. Supply all three or none. |
| `stop` | 0/1 or false/true. An edge from false to true starts one request. An initial true value generates a request with insufficient history. |
| `run` | Recording or independent trial ID. Default `1`. All events with this ID stay together during fitting and calibration. |
| `mode` | Constant within the run. Use distinct labels for different controllers, stop mechanisms and settings. Default `default`. |
| `payload_kg` | Optional nonnegative mass. If present, supply it on every row and keep it constant within each run. |

Provide at least one joint or the XYZ point. A point trajectory can come from measured telemetry or separate forward kinematics. Stopfit cannot reconstruct it from joint angles alone. It cannot detect degrees entered as radians, an incorrect frame, stale signals or a mismatched channel order.

Map existing names without modifying your data.

```sh
stopfit analyze arm.csv --time stamp --joints shoulder,elbow --xyz px,py,pz --stop cancel --out session
```

A stop-request time can also lie between samples. Supply a second file with columns `run,time_s` on the position log's clock. Use `time_s` as the sole field for one unnamed run. Omit `stop` from the position file when using an events file. Unlisted runs contribute no requests.

```sh
stopfit analyze states.csv --events requests.csv --out stops
stopfit compare states.csv new.csv --events requests.csv --trial-events new-requests.csv --out changes
```

If no stop signal is present, `analyze` finds natural pauses. An explicitly requested but missing column is an error, including `--stop stop` or `read_csv(path, stop="stop")`. A recorded stop column with no rising edge produces an empty request ledger. To deliberately ignore labels, use `--pauses`.

## Commands and positions

Use `stopfit holds` for matched **position commands** and measured states. It searches for repeated commands after a change. It skips continuously unchanged commands that start in the first sample, because their original onset is unknown.

```sh
stopfit holds examples/flat-command.csv --out drift
```

The example shows 0.07 radians of movement after a flat command begins. For LeRobot, check the meaning of each selected action and state channel. The format also allows actions with completely different meanings. See the [Parquet and CSV recipe](field-openarm.md#check-your-own-logs).

## Sampling and thresholds

The following settings apply to `analyze`, `scan` and `compare`. They describe the measurement, so changing them changes the target itself.

| Option | Default | Purpose |
| --- | ---: | --- |
| `--joint-tol` | 0.02 | Maximum absolute angular speed for low motion, rad/s |
| `--point-tol` | 0.005 | Maximum point speed for low motion, m/s |
| `--dwell-ms` | 100 | Minimum consecutive low-motion duration, also at least three intervals |
| `--history-ms` | 65 | Trailing window for the initial speed estimate |
| `--gap-ms` | 55 | Largest admitted adjacent sample interval |
| `--horizon-ms` | 1000 | Maximum request-to-confirmation duration |
| `--lookback-ms` | 400 | Prior window for locating a natural pause's peak, `analyze` only |
| `--coverage` | 0.90 | Nominal simultaneous response coverage per exchangeable run with supported requests |
| `--stride` | 1 | Query every Nth sample within each run, `scan` only |
| `--alpha` | 0.01 | One-sided threshold shared across stop modes, `compare` only |

Defaults are example definitions. Inspect the sensor resolution, sampling jitter and intended meaning of the measurement when interpreting results. The default gap threshold excludes data slower than roughly 18 Hz. Larger gaps lose information even if the threshold is raised.

## Output files

| File | Contents |
| --- | --- |
| `report.html` | Local dashboard with traces, event browser, support and status summaries |
| `summary.json` | Counts, censoring, settings, model status, conditional distributions, comparison results |
| `events.csv` | All request outcomes or all qualifying natural pauses, per-joint peaks, fitted lag where available |
| `predictions.csv` | Scan output. Unsupported rows have a status and no numerical prediction. |
| `comparison.csv` | Later-batch outcomes with predicted values, differences and support status |
| `diff.csv`, `diff.json` | Repeated-command comparisons, timing, gain, residual and support per run and joint |
| `index.html`, `holds.json`, `holds.csv` | Separate hold-window analysis |

The event and scan charts are previews. Above 1,200 events or 10,000 scan states the report thins the data, retaining the largest displayed displacement. Individual event plots use at most 160 samples. Use the CSV for every result. The report escapes user labels. The CSV writer adds a leading apostrophe to text beginning with a spreadsheet formula prefix.

### Interpreting missing measurements

| Status | Reason |
| --- | --- |
| `short_history`, `history_gap` | Insufficient recent position observations or an interrupted speed window |
| `weak_entry` | Entry speed is small or the immediately preceding interval was already quiet |
| `motion_unresolved` | The first post-marker interval is already part of a sustained quiet period |
| `sample_gap` | A gap interrupts the evidence needed to verify a quiet window |
| `overlap` | A subsequent request arrived before a rest could be confirmed |
| `truncated` | Recording ended before confirmation and before the horizon |
| `no_rest` | No qualifying window within the horizon |

Any unresolved reference request disables the predictive fit for **that mode**. An incomplete stop could be the longest one. Silently discarding it would make the fitted sample optimistic.

### Interpreting missing predictions

`too_few_runs`, `too_few_events`, `insufficient_support` and `no_requests` describe the availability of calibration data. `unknown_mode`, `payload_missing_or_unexpected`, `payload_range`, `pose_range`, `speed_range`, `direction` and `sparse` indicate a lack of comparable prior observations. `invalid_curve` means the fitted value was nonphysical. See [the support checks](method.md#support-and-calibration).

### Exit codes

- **0** means the requested analysis completed. A single measured request can return 0 without enough runs to fit a model.
- **2** means input, schema, options or output failed.
- **3** means no qualifying events, unresolved request measurements, or no qualifying holds. For a scan it means no estimates or at least one rejection beyond `short_history` and `weak_entry`. For a comparison it means a detected shift or incomplete evidence.

The demos return 0 on successful generation. A replay comparison returns 3 if any selected row is outside tolerance or incomplete. No exit code authorizes robot operation.

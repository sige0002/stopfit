# Can the comparison separate lag from gain?

We took two public ALOHA tasks, copied the measured trajectories and introduced known changes into one copy. The recorded commands stayed the same. This measures recovery of **injected changes** under controlled conditions. The datasets contain ordinary demonstrations. Neither provides a ground-truth controller upgrade or measured transport delay.

The motivating problem appears in [Universal Robots ROS driver issue 279](https://github.com/UniversalRobots/Universal_Robots_ROS_Driver/issues/279), where an operator compares commanded and measured motion while investigating teleoperation lag. The [UMI paper](https://umi-gripper.github.io/umi.pdf) also explains why timing matters when coordinating policies and physical devices. Stopfit measures relative changes between repeated recordings. For physical parameter estimation and simulator identification, see [ActuatorID.jl](https://github.com/KarinaKKarinaK/ActuatorID.jl).

## Results on a separate task

We chose the estimator and baseline settings using the cabinet recording. We then evaluated all 50 static coffee episodes, each with 12 arm axes. All values below concern the **timing** decision only. The CLI also checks gain, bias and residual limits.

### Near a 20 ms tolerance

The harder test adds a signed shift of 15–25 ms, gain or offset changes, independent noise and a short disturbance. A timing change is positive if its magnitude exceeds 20 ms. Of 600 trials, 282 exceed that limit. Stopfit withheld 32 estimates, leaving 267 positives and 301 negatives on a common evaluation set.

| Method | False alarms | Misses | Correct on common 568 | Correct on all 600 | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| Change in tracking RMSE | 113 | 133 | 322 | 341 | 0 |
| RMSE between recordings | 195 | 82 | 291 | 307 | 0 |
| Global normalized cross-correlation | 65 | 54 | 449 | 470 | 0 |
| Tuned five-block cross-correlation | 11 | 8 | 549 | **571** | 0 |
| Stopfit | **2** | **4** | **562** | 562 | 32 |

False alarms and misses refer to the common 568. Stopfit made six timing errors there, compared with 19 for the strongest correlation baseline. Across all 600, that baseline made 29 mistakes. Stopfit made six mistakes and left 32 unanswered. If every unanswered case counts as a failure, the five-block baseline wins. Stopfit flags unsupported results for inspection in CI.

### Larger shifts and unchanged timing

Half the trials have 25–65 ms of signed shift. Half have unchanged timing. In both groups, some signals also change in gain or bias. We repeat each test with a 600 ms disturbance added to the second reading. The table measures errors on the **same supported rows for every estimator**.

| Test | Method | Mean timing error | 95th percentile | Mean gain error |
| --- | --- | ---: | ---: | ---: |
| Independent noise, 586/600 | Global correlation | 0.472 ms | 1.188 ms | 0.011 pp |
|  | Five-block correlation | 0.261 ms | 0.674 ms | 0.123 pp |
|  | Stopfit | **0.122 ms** | **0.320 ms** | **0.010 pp** |
| Added disturbance, 576/600 | Global correlation | 2.812 ms | 9.113 ms | 0.700 pp |
|  | Five-block correlation | 0.423 ms | 1.438 ms | 0.248 pp |
|  | Stopfit | **0.124 ms** | **0.336 ms** | **0.010 pp** |

Errors are absolute. Gain is in percentage points. The five-block baseline correctly classified all 600 timing cases in both tests. Stopfit classified every supported case correctly. In the disturbance test it withheld 19 cases for insufficient segment support and five for unstable estimates. Using only the change in tracking RMSE gave 357 correct decisions out of 600 on that test.

**No-change control.** Passing each original recording twice through the public API gave 1,020 within tolerance on cabinet. On coffee, 588 were within tolerance and 12 had no estimate. Zero were flagged as exceeding tolerances. Reusing an identical file checks numerical consistency. Two real executions can differ much more.

## How to reproduce

From a checkout, the following command downloads about 12.4 MB of tabular data, checks the SHA-256 digests and uses temporary files. It requires no robot, videos or GPU.

```sh
python -m pip install '.[replay]'
python bench/paired.py --out results.json
```

For offline use, pass `--cabinet PATH --coffee PATH` pointing to `data/chunk-000/file-000.parquet` from each pinned revision. [Benchmark script](../bench/paired.py) · [Recorded results and dependency versions](../bench/paired-results.json) · [Estimator and limitations](replay-diff.md)

| Source | Episodes | Samples per episode | Rate | License |
| --- | ---: | ---: | ---: | --- |
| [LeRobot ALOHA mobile cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) | 85 | 1,500 | 50 Hz | Apache-2.0 |
| [LeRobot ALOHA static coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) | 50 | 1,100 | 50 Hz | MIT |

### Procedure

- Select arm positions 0–5 and 7–12. Exclude both grippers. Use the same channel order in command and state. Center each axis on its original measurement median and divide both signals by that measurement's 5th–95th percentile span.
- Generate the second response by linearly interpolating the original position at shifted timestamps. Apply either an 8% gain change, a 2% offset, or neither, with balanced groups and random signs. Add independent Gaussian noise to both readings with standard deviation 0.1% of the original span. A disturbance, when included, offsets 30 consecutive samples by 10% of span with a random sign and location.
- Preserve the command samples in both files. Write two LeRobot-style Parquet tables. Use the public `compare_replays` API and its defaults, including a ±120 ms search. The random seed is 31977 with deterministic task, episode and axis offsets.
- Tune the two RMSE decision thresholds for classification accuracy on the first 15 cabinet episodes across the two disturbance conditions. For each correlation baseline, minimize mean absolute timing error on the same 15. The primary estimator was developed on cabinet, including inspection of its results. Coffee was reserved for transfer. A later numerical guard against periodic aliases did not change either dataset's results.

### Baselines

The tracking baseline uses the absolute change in RMS command error. The second baseline computes RMS between the two measured responses. The strongest alignment baseline uses [SciPy cross-correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html) directly between the two measured traces. It normalizes position or first-difference data independently at each lag and keeps the overlap length fixed. Three-point parabolic peak refinement allows fractional shifts. A line fitted after alignment compensates for gain and offset.

We evaluated Gaussian smoothing widths of 0, 1, 3 and 5 samples, position or first differences, and the whole recording or medians of three or five blocks. This gives 24 configurations. The best global method used first differences with one-sample smoothing. The best overall used the median of five position estimates with one-sample smoothing. Those choices remained fixed for coffee. The broader literature includes [fractional delay estimation with dynamic models](https://www.sciencedirect.com/science/article/abs/pii/S0005109821006464). This experiment evaluates the specified correlation methods and RMSE criteria only.

### What does a fraction of a millisecond mean here?

The public data were recorded every **20 ms**. We generated known fractional shifts by interpolating those data. Estimating one shared shift over hundreds of samples can give small errors on that constructed task. Linear interpolation also matches the estimator's model. These numbers give no evidence that a 50 Hz logger resolves physical events to sub-millisecond precision.

Adjacent samples, axes within an episode and paired challenges are correlated. Counts describe these particular recordings. Controller dynamics, unequal sample clocks, sensor filtering, contact and time-varying delays can invalidate the fitted model. See the [filtering counterexample](replay-diff.md#method-and-failure-cases).

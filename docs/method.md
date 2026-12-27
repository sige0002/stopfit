# What Stopfit measures

Stopfit uses the recorded marker as time zero. A marker at the policy server, a marker at the controller and the actual beginning of deceleration can be three different events. The interval between them can dominate short stops. [Marvel and Norcross](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=914783) distinguish reaction and braking distances in their discussion of speed and separation monitoring.

## From samples to events

1. The estimate of entry velocity uses an ordinary least-squares line per coordinate on the trailing history window, ending at the last sample at or before the marker. Use at least three samples, extending the window backwards if necessary. The observed time span must cover at least half the configured history. A gap invalidates the fit. The entry position for prediction is also the last available sample.
2. For measurement only, linearly interpolate the position at a between-sample request. Evaluate each recorded interval by its secant velocity. The motion level is the larger of the largest absolute joint speed divided by the joint tolerance and the Euclidean point speed divided by the point tolerance. Use the available signals.
3. A motion level at or below one marks a quiet interval. Require an entry level of at least three, and a nonquiet interval immediately before the last pre-request sample. The first sustained quiet block after the marker must span at least three intervals and the requested dwell duration. It must be observable through confirmation, before a new request or a sampling gap.
4. Report the time to the beginning of that block as `rest_ms` and the time to its first verified completion as `confirmed_ms`. A later interval above tolerance before the next request, gap, log end or horizon sets `resumed`. Report `drop10_ms` at the first interval end where the motion level is at most 90% of its entry value. This diagnostic can react to a single noisy sample.
5. From the marker through confirmation, the peak joint excursion is the largest absolute change of any joint. Point excursion is the largest Euclidean distance from the reference point. The final offset is evaluated at confirmation. Point travel sums segment lengths. An overshoot can make these three quantities very different.

The comparisons with motion levels one and three allow a numerical tolerance of `1e-10` in dimensionless motion level. This keeps decimal samples exactly at the specified speed from crossing the threshold due to floating point rounding. Use times relative to the run start to preserve timestamp resolution.

For a log with no request channel, the algorithm finds sustained quiet spans and searches the previous uninterrupted lookback window for the latest peak in fitted motion level before each span. The search stops at a previous pause or gap. A pause reports `resumed` when the first interval following the quiet span exceeds tolerance and ends within the horizon from the peak, with no intervening gap. The retrospective anchor allows descriptive comparisons only. These events cannot enter the request estimator.

The [hold-window detector](field-openarm.md) uses a separate command-based definition. A recorded plateau can be caused by a held reference, rounding or stale telemetry. Hold windows never enter the request estimator.

## Fitting lag and deceleration

For labelled events, Stopfit optionally fits a simple motion signature. Let the initial velocity vector be **v**, the fitted delay be a, and the end of the ramp be b. Relative position at elapsed time t follows the model

```text
position(t) = v × [ t − (max(0, t − a)² − max(0, t − b)²) / (2 × (b − a)) ]
```

The fit minimizes the integrated squared error in interval velocities, normalized by the entry velocity norm. It includes the first quiet interval. It uses joint coordinates when present and otherwise the recorded point. The deceleration magnitude is the maximum absolute entry joint speed, or the point speed, divided by the ramp duration.

Two refinement passes search 31 candidate lags and 13 end times around the observed quiet boundary. To report parameters, the fit needs at least eight intervals, relative RMS error at most 0.08, a ramp at least four times the largest sample interval, and a fitted lag at least one such interval. The search skips records longer than 5,000 points in the fit segment. A failed fit leaves the directly measured metrics intact.

The fitted parameters describe this particular constant-deceleration approximation. They cannot identify which electronics, controller logic, physical limits or load caused the response. An imperfect curve fit does not invalidate observed motion.

## Support and calibration

A model predicts time to low motion and peak displacement directly from position history. The lag fit above is optional and never enters the predictor.

- Partition by `mode`. Use the first two thirds of distinct runs in file order for fitting, shortening this prefix if the requested calibration rank needs more runs. Require 12 fitting runs and 16 fitting requests per mode. At the default 90% coverage, a minimum of nine calibration runs with supported observations is needed. With one request per run, start with at least 25 runs. More are typically necessary.
- Represent each initial state by speeds, their squares, positions, velocity directions and optional payload. Include products between motion terms and context. Scale features with fitting-set ranges. Fit one ridge regression per target with an unpenalized intercept. Choose the penalty from 0.001, 0.1, 1, 10 and 100 by four-fold mean absolute error, keeping each fitting run in a single fold. Feature scaling is shared within the fitting prefix.
- Require compatible mode, axis order, point availability and payload availability. Speeds and payloads must lie within observed ranges up to numerical tolerance. The pose range admits a buffer of 0.01 rad per joint and 0.002 m per point component.
- Require a **single** fitted event whose velocity direction has cosine similarity at least 0.8 in every active channel group and whose largest scaled feature difference is at most 0.40. Compare speeds divided by the larger of their fitted maximum and tolerance. Scale the other features by fitted ranges with lower bounds of 0.10 rad, 0.02 m, 1 direction unit and 0.1 kg. These are explicit engineering heuristics. They cannot detect a changed controller, clock error or unobserved load.

For response j, divide absolute prediction error by the larger of the prediction, one quarter of the fitting median and a small numerical floor. Each calibration run contributes its **maximum** score over all supported requests and output dimensions. Skip runs containing no supported requests and report how many were retained. With m retained runs and coverage c, use the score at one-based rank `ceil((m + 1) × c)`. If that rank exceeds m, withhold predictions. Each reported interval uses the corresponding scale times that score on each side of the prediction, clipping the lower end at zero.

This is a grouped application of [split conformal regression](https://arxiv.org/abs/1604.04173). Its interpretation requires exchangeable independent runs given the fitted model and the same support rule, conditioning on runs with supported requests. It is a marginal target across comparable runs. It gives no per-pose guarantee, no continuous-time bound and no simultaneous guarantee over all hypothetical requests in a path scan. Splitting a single correlated recording into many artificial run IDs breaks the interpretation.

## Checking a new batch

`stopfit compare` uses historical data for fitting and calibration. The new batch needs distinct run IDs and the same measurement settings. The test score uses **signed** excess, measured minus expected, divided by the same scale. Per run, keep the maximum across outcomes and supported requests. This focuses the test on responses that became larger.

For the rank test and `above_band`, round normalized scores and the band threshold to ten decimal places. This reduces false distinctions between otherwise identical traces recorded with different time origins. The reported measurements and differences retain full precision.

Within each mode, compare the trial scores to historical calibration scores using a one-sided permutation test of the sum of trial midranks. The trial-larger fraction counts the probability that a randomly selected trial score is larger than a historical score, awarding half credit for ties. Use 4,095 random permutations with a fixed seed and [add one to the numerator and denominator](https://arxiv.org/abs/1603.05766) of the tail fraction. Multiply the resulting p-value by the number of trial modes, capped at one. Flag a shift when the adjusted value is at most `--alpha`, default 0.01.

At least five supported trial runs are required. An unresolved trial request suppresses the test for its mode. If some comparisons are unsupported, the overall status is incomplete unless a shift was detected among supported runs. A missing mode in the trial provides no evidence about that mode. The command tests only trial modes.

A p-value requires exchangeable run scores under the null. Changes in hardware, run lengths, sampling, held-out support, speed mix or sensor quality can break that assumption. Treat comparisons under such shifts as exploratory. Repeatedly testing the same history also changes the interpretation. A small p-value does not identify a cause, and failure to detect a change does not establish equivalence.

## Limits

- Only sampled motion is observable. Sensor filtering, repeated samples, interpolation and aliasing can hide motion. A quiet block can be followed by drift or reversal.
- The input log may lack the states, disturbances or command paths that determine stopping behavior. Extrapolation checks cover recorded features only.
- Timings are relative to the supplied clock and marker. Trigger definition and sampling resolution affect every comparison.
- The program estimates observed response under similar conditions. It cannot infer maximum possible braking, energy absorption limits, power-loss behavior or protective-function performance.

# Can a log predict motion after a request on a coupled arm?

In an independent [MuJoCo replay](../bench/mujoco_arm.py), Stopfit could estimate the peak displacement of the tool in 172 of 180 test runs **without a payload label**. A generic tree ensemble had a slightly smaller mean absolute error on the same runs. Stopfit also exposes which cases lack support and reports calibrated intervals.

The arm in this experiment is synthetic. The dimensions, feedback and actuator saturation belong to the data generator only. No measured hardware performance or physical safety margin can be inferred.

## Results

Error is the absolute difference between the prediction and the largest Euclidean tip displacement from the request sample over the remaining simulated recording. Positions are logged at 250 Hz. All estimators are scored on exactly the same rows **within each column**. Each cell gives the mean absolute error followed by the 95th percentile of absolute error, in mm.

| Estimator | No payload label, 172 runs | With payload label, 168 runs |
| --- | ---: | ---: |
| Fitted delay and constant deceleration | 4.762 / 12.082 | 4.825 / 12.100 |
| [Extra Trees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html), 200 trees | **4.429 / 11.852** | 3.615 / 9.785 |
| Stopfit | 4.628 / 13.224 | **3.517 / 9.418** |

- Without the mass labels, four runs were outside the fitted pose range and four were outside the speed range. The tool interval contained the reference peak in 163/172 cases. Median interval width was 18.51 mm.
- With labels, four more runs lacked nearby examples. The interval contained the peak in 149/168 cases. Median width was 12.83 mm.
- The two columns have different support, so comparing them directly mixes the effect of extra information with a change in the scored population. The speed-only baseline is identical in both experiments. Its error changes because of the different rows.

The configured calibration target is 90% for the joint set of responses. These counts check only the tool peak, using the entire remaining recording instead of ending at the first confirmed rest. They do not measure simultaneous coverage of all responses. We used a single seeded experiment, so small differences in accuracy may reverse on other samples.

## What the estimators see

The generator runs [MuJoCo's split Euler step](https://mujoco.readthedocs.io/en/stable/programming/simulation.html) at 500 Hz. It simulates three coupled rotary joints under gravity, a tip load of 0, 250 or 500 g, four families of initial velocity directions, and randomized poses and speeds. The controller cancels the modeled bias and passive forces. A delay of 12–44 ms separates the recorded request from the switch to saturated joint damping. The limits, mechanism, control law and actual delay are hidden from the estimators. There is no sensor noise, contact or drive shutdown.

Of 540 independent runs, the first 240 train the models, the next 120 calibrate Stopfit and the final 180 are held out. The estimator sees joint and tip positions through the request time. It estimates velocity from preceding position samples. The last two methods can also use the payload label in the second experiment. The first fits nonnegative coefficients for a linear and a quadratic term in entry speed. The public replay code removes all post-request data from the Stopfit queries before scoring.

## Reproduce

From the repository root, run the following with Python 3.12. No asset download is needed after installation.

```sh
python -m pip install . mujoco==4.2.0 scikit-learn==1.10.0 scipy==1.18.1 numpy==2.5.5
python bench/mujoco_arm.py
```

For an example on actual unlabelled teleoperation logs, see [OpenArm hold windows](field-openarm.md).

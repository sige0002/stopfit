"""Check for a shift towards longer/larger responses in a separate release log."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .measure import Analysis, Event
from .model import Model, Profile, _targets
from .trace import _finite

DRAWS = 4095
# Equivalent measurements on slightly shifted clocks can differ by a few ulps.
# Rank dimensionless scores at a fixed resolution so such ties remain ties.
SCORE_DECIMALS = 10


@dataclass(frozen=True)
class Comparison:
    status: str
    modes: list[dict]
    rows: list[dict]
    alpha: float

    def describe(self) -> dict:
        return dict(
            status=self.status,
            modes=self.modes,
            alpha=self.alpha,
            permutations=DRAWS,
            statuses=dict(Counter(row["status"] for row in self.rows)),
        )


def _test(control: list[float], trial: list[float]) -> tuple[float, float]:
    """One-sided permutation test of the trial midrank sum. Exact integer ties."""
    a, b = len(control), len(trial)
    scores = np.array(control + trial)
    ordered = np.sort(scores)
    ranks2 = np.searchsorted(ordered, scores) + np.searchsorted(ordered, scores, side="right") + 1
    observed = int(ranks2[a:].sum())
    probability = (observed - b * (b + 1)) / (2 * a * b)
    rng = np.random.default_rng(71707)
    extreme = sum(rng.permutation(ranks2)[:b].sum() >= observed for _ in range(DRAWS))
    return (int(extreme) + 1) / (DRAWS + 1), probability


def _score(events: list[Event], profile: Profile | None) -> tuple[list[float], list[dict]]:
    rows = []
    scores: dict[str, float] = {}
    for event in events:
        row = dict(run=event.run.name, time_s=event.time_s, mode=event.run.mode)
        rows.append(row)
        if event.state is None or event.status != "measured":
            row["status"] = event.status
            continue
        if profile is None or profile.curve is None or profile.multiplier is None:
            row["status"] = profile.status if profile is not None else "unknown_mode"
            continue
        match = profile.curve.match(event.state)
        if match.estimate is None or match.scale is None:
            row["status"] = match.status
            continue
        delta = _targets(event) - match.estimate
        score = round(float(np.max(delta / match.scale)), SCORE_DECIMALS)
        scores[event.run.name] = max(scores.get(event.run.name, -np.inf), score)
        row.update(
            status="compared",
            score=score,
            above_band=score > round(profile.multiplier, SCORE_DECIMALS),
        )
        for i, key in enumerate(profile.curve.targets):
            row[key] = event.targets()[key]
            row[f"expected_{key}"] = float(match.estimate[i])
            row[f"delta_{key}"] = float(delta[i])
    return list(scores.values()), rows


def compare(
    reference: Analysis, trial: Analysis, *, coverage: float = 0.90, alpha: float = 0.01
) -> tuple[Model, Comparison]:
    """Fit on historical runs and test for larger responses on different labelled runs."""
    from .model import fit

    alpha = _finite(alpha, "alpha")
    if not 0 < alpha <= 0.1:
        raise ValueError("alpha must lie in (0, 0.1]")
    if not trial.trace.labelled:
        raise ValueError("comparison requires labelled requests in both logs")
    if (
        reference.trace.axes != trial.trace.axes
        or reference.trace.has_point != trial.trace.has_point
        or reference.settings != trial.settings
    ):
        raise ValueError("use identical coordinates and settings in both cohorts")
    if {r.name for r in reference.trace.runs} & {r.name for r in trial.trace.runs}:
        raise ValueError("reference and trial must use distinct run identifiers")
    model = fit(reference, coverage)
    modes = list(dict.fromkeys(run.mode for run in trial.trace.runs))
    rows = []
    results = []
    shifted = False
    incomplete = False
    for mode in modes:
        profile = model.profiles.get(mode)
        new = [e for e in trial.events if e.run.mode == mode]
        scores, record = _score(new, profile)
        rows.extend(record)
        count = sum(row["status"] == "compared" for row in record)
        result = dict(mode=mode, trial_runs=len(scores), compared=count, requests=len(new))
        results.append(result)
        unresolved = any(e.status != "measured" for e in new)
        if unresolved or len(scores) < 5 or profile is None or profile.curve is None:
            result["status"] = "unresolved_requests" if unresolved else "insufficient_support"
            incomplete = True
            continue
        fitting = {e.run.name for e in profile.curve.train}
        old = [e for e in reference.events if e.run.mode == mode and e.run.name not in fitting]
        control, _ = _score(old, profile)
        p, prob = _test(control, scores)
        alert = p * len(modes) <= alpha
        shifted |= alert
        incomplete |= count < len(record)
        result.update(
            status="shift" if alert else "no_shift_detected",
            reference_runs=len(control),
            p_value=p,
            corrected_p=min(1.0, p * len(modes)),
            trial_larger=prob,
            reference_median=float(np.median(control)),
            trial_median=float(np.median(scores)),
        )
    status = "shift" if shifted else ("incomplete" if incomplete else "no_shift_detected")
    return model, Comparison(status, results, rows, alpha)

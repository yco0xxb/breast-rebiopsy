from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .calibration import fit_logistic_calibration
from .discrimination import Index, Real, Scores, area_pair, probabilities


@dataclass(frozen=True)
class Interval:
    estimate: float | None
    low: float | None
    high: float | None
    accepted: int
    attempted: int


def percentile(estimate: float | None, observed: list[float], attempted: int, confidence: float) -> Interval:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be interior")
    if len(observed) < 2:
        return Interval(estimate, None, None, len(observed), attempted)
    tail = (1 - confidence) / 2
    low, high = np.quantile(observed, [tail, 1 - tail])
    return Interval(estimate, float(low), float(high), len(observed), attempted)


class SiteResampling:
    def __init__(self, labels: Sequence[str], seed: int) -> None:
        by_site: dict[str, list[int]] = {}
        for index, value in enumerate(labels):
            by_site.setdefault(value, []).append(index)
        if len(by_site) < 2:
            raise ValueError("site bootstrap requires at least two hospitals")
        self.clusters = tuple(np.array(by_site[k], dtype=np.int64) for k in sorted(by_site))
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Index:
        count = len(self.clusters)
        selected = self.rng.integers(count, size=count)
        return np.concatenate([self.clusters[int(i)] for i in selected])


def site_intervals(
    sample: Scores,
    sites: Sequence[str],
    repeats: int = 2000,
    seed: int = 17,
    confidence: float = 0.95,
    with_calibration: bool = True,
) -> dict[str, dict[str, object]]:
    if len(sites) != sample.n or repeats < 2:
        raise ValueError("invalid site-resampling design")
    design = SiteResampling(sites, seed)

    def estimates(values: Scores) -> dict[str, float | None]:
        both = values.cases not in (0, values.n)
        auc, ap = area_pair(values) if both else (None, None)
        result: dict[str, float | None] = {"auroc": auc, "auprc": ap}
        if with_calibration:
            regression = fit_logistic_calibration(values)
            result.update(slope=regression.slope, intercept=regression.intercept)
        return result

    point = estimates(sample)
    values: dict[str, list[float]] = {k: [] for k in point}
    cached: dict[tuple[int, ...], dict[str, float | None]] = {}
    for _ in range(repeats):
        idx = design.sample()
        signature = tuple(np.bincount(idx, minlength=sample.n)[c[0]] for c in design.clusters)
        if signature not in cached:
            stats = estimates(sample.choose(idx))
            if len(cached) < 2048:
                cached[signature] = stats
        else:
            stats = cached[signature]
        for key, estimate in stats.items():
            if estimate is not None:
                values[key].append(estimate)
    return {k: asdict(percentile(v, values[k], repeats, confidence)) for k, v in point.items()}


def placements(cases: Real, controls: Real) -> tuple[Real, Real]:
    negative = np.sort(controls)
    positive = np.sort(cases)
    left = negative.searchsorted(cases, side="left")
    right = negative.searchsorted(cases, side="right")
    pos = (left + right) / (2 * controls.size)
    left = positive.searchsorted(controls, side="left")
    right = positive.searchsorted(controls, side="right")
    neg = 1.0 - (left + right) / (2 * cases.size)
    return pos, neg


@dataclass(frozen=True)
class PairedArea:
    difference: float
    standard_error: float
    p: float
    low: float
    high: float


def delong(sample: Scores, competitor: ArrayLike, confidence: float = 0.95) -> PairedArea:
    other = probabilities(competitor)
    if other.shape != sample.p.shape:
        raise ValueError("paired model scores must have identical support")
    if min(sample.cases, sample.n - sample.cases) < 2:
        raise ValueError("paired DeLong requires at least two cases and controls")
    if not 0 < confidence < 1:
        raise ValueError("invalid confidence")
    case = sample.y == 1
    main_pos, main_neg = placements(sample.p[case], sample.p[~case])
    comp_pos, comp_neg = placements(other[case], other[~case])
    pos = main_pos - comp_pos
    neg = main_neg - comp_neg
    difference = float(pos.mean())
    variance = float(pos.var(ddof=1) / pos.size + neg.var(ddof=1) / neg.size)
    error = variance**0.5
    p = float(2 * norm.sf(abs(difference) / error)) if error else float(difference == 0.0)
    delta = float(norm.ppf((1 + confidence) / 2)) * error
    return PairedArea(difference, error, p, difference - delta, difference + delta)


def holm(pvalues: ArrayLike) -> Real:
    p = probabilities(pvalues)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate((p.size - np.arange(p.size)) * p[order])
    result = np.empty_like(p)
    result[order] = np.minimum(1.0, adjusted)
    return result


def comparison_family(sample: Scores, competitors: dict[str, Real]) -> list[dict[str, object]]:
    results = [(name, delong(sample, risk)) for name, risk in competitors.items()]
    adjusted = holm([value.p for _, value in results])
    return [
        {"comparator": name, **asdict(result), "holm_p": float(p), "family_size": len(results)}
        for (name, result), p in zip(results, adjusted, strict=True)
    ]

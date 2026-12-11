from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import chi2, norm

from .contracts import BANDS, ratio
from .discrimination import Real, Scores


def log_odds(values: Real) -> Real:
    limit = np.finfo(np.float64).eps
    return np.asarray(logit(np.clip(values, limit, 1.0 - limit)), dtype=float)


@dataclass(frozen=True)
class Recalibration:
    intercept: float | None
    slope: float | None
    intercept_se: float | None
    slope_se: float | None
    reason: str | None

    def as_record(self) -> dict[str, object]:
        return asdict(self)


def fit_logistic_calibration(sample: Scores) -> Recalibration:
    if sample.cases in (0, sample.n):
        return Recalibration(None, None, None, None, "one outcome class")
    predictor = log_odds(sample.p)
    scale = predictor.std()
    if scale <= 1e-12:
        return Recalibration(None, None, None, None, "constant predictor")
    cases = predictor[sample.y == 1]
    controls = predictor[sample.y == 0]
    if cases.min() >= controls.max() or controls.min() >= cases.max():
        return Recalibration(None, None, None, None, "complete or quasi separation")
    center = predictor.mean()
    x = np.column_stack([np.ones(sample.n), (predictor - center) / scale])

    def objective(beta: Real) -> tuple[float, Real]:
        linear = x @ beta
        value = np.logaddexp(0.0, linear) - sample.y * linear
        return float(value.sum()), x.T @ (expit(linear) - sample.y)

    def hessian(beta: Real) -> Real:
        risk = expit(x @ beta)
        return np.asarray(x.T @ ((risk * (1 - risk))[:, None] * x), dtype=np.float64)

    result = minimize(
        objective,
        [logit(sample.prevalence), 0.0],
        jac=True,
        hess=hessian,
        method="trust-exact",
        options={"gtol": 1e-8},
    )
    if np.linalg.norm(objective(result.x)[1], ord=np.inf) > max(1e-6, sample.n * 1e-8):
        return Recalibration(None, None, None, None, "score equations did not converge")
    information = hessian(result.x)
    if np.linalg.cond(information) > 1e12:
        return Recalibration(None, None, None, None, "ill-conditioned curvature")
    transform = np.array([[1.0, -center / scale], [0.0, 1.0 / scale]])
    beta = transform @ result.x
    covariance = transform @ np.linalg.inv(information) @ transform.T
    errors = np.sqrt(np.diag(covariance))
    return Recalibration(float(beta[0]), float(beta[1]), float(errors[0]), float(errors[1]), None)


def calibration_in_large(sample: Scores) -> dict[str, float | None]:
    predicted = float(sample.p.sum())
    variance = float((sample.p * (1 - sample.p)).sum())
    p_value = float(2 * norm.sf(abs(sample.cases - predicted) / np.sqrt(variance))) if variance else None
    offset = None
    if 0 < sample.cases < sample.n:
        linear = log_odds(sample.p)

        def residual(intercept: float) -> float:
            return float(expit(linear + intercept).sum() - sample.cases)

        offset = float(brentq(residual, -90.0, 90.0))
    return {"offset_intercept": offset, "score_test_p": p_value, "expected_cases": predicted}


@dataclass(frozen=True)
class Band:
    lower: float
    upper: float
    n: int
    upgrades: int
    expected: float

    def report(self) -> dict[str, float | int | None]:
        return {
            **asdict(self),
            "observed_risk": ratio(self.upgrades, self.n),
            "mean_prediction": ratio(self.expected, self.n),
            "observed_expected": ratio(self.upgrades, self.expected),
        }


def risk_bands(sample: Scores, edges: tuple[float, ...] = BANDS) -> tuple[Band, ...]:
    boundaries = np.array((0, *edges, 1), dtype=float)
    if not np.isfinite(boundaries).all() or np.any(np.diff(boundaries) <= 0):
        raise ValueError("risk cut points must increase strictly inside (0,1)")
    assignment = np.searchsorted(edges, sample.p, side="right")
    output = []
    for index, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        select = assignment == index
        output.append(
            Band(
                float(a),
                float(b),
                int(select.sum()),
                int(sample.y[select].sum()),
                float(sample.p[select].sum()),
            )
        )
    return tuple(output)


def grouped_goodness(bands: tuple[Band, ...]) -> dict[str, int | float | None]:
    terms = []
    for band in bands:
        if band.n == 0:
            continue
        variance = band.expected * (1 - band.expected / band.n)
        if variance == 0:
            if band.upgrades != band.expected:
                return {"statistic": None, "df": None, "p": None}
            continue
        terms.append((band.upgrades - band.expected) ** 2 / variance)
    degrees = len(terms) - 2
    if degrees <= 0:
        return {"statistic": None, "df": None, "p": None}
    statistic = float(sum(terms))
    return {"statistic": statistic, "df": degrees, "p": float(chi2.sf(statistic, degrees))}


def calibration_panel(sample: Scores) -> dict[str, object]:
    bands = risk_bands(sample)
    return {
        "logistic": fit_logistic_calibration(sample).as_record(),
        "in_large": calibration_in_large(sample),
        "bands": [band.report() for band in bands],
        "grouped_goodness": grouped_goodness(bands),
        "brier": float(np.mean(np.square(sample.y - sample.p))),
    }

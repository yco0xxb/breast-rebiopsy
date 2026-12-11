from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contracts import ratio

Real: TypeAlias = NDArray[np.float64]
Index: TypeAlias = NDArray[np.int64]


def vector(values: ArrayLike, name: str) -> Real:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size:
        raise ValueError(f"{name} needs a nonempty vector")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values")
    return array


def truth(values: ArrayLike) -> Index:
    array = vector(values, "outcome")
    if np.any((array != 0) & (array != 1)):
        raise ValueError("outcome must be binary")
    return array.astype(np.int64)


def probabilities(values: ArrayLike) -> Real:
    array = vector(values, "risk")
    if np.any((array < 0) | (array > 1)):
        raise ValueError("risk must be a probability")
    return array


@dataclass(frozen=True)
class Scores:
    y: Index
    p: Real

    @classmethod
    def pair(cls, outcome: ArrayLike, probability: ArrayLike) -> Scores:
        labels = truth(outcome)
        risk = probabilities(probability)
        if labels.size != risk.size:
            raise ValueError("outcome and risk are misaligned")
        return cls(labels, risk)

    def choose(self, index: ArrayLike) -> Scores:
        ids = np.asarray(index)
        return Scores.pair(self.y[ids], self.p[ids])

    @property
    def n(self) -> int:
        return int(self.y.size)

    @property
    def cases(self) -> int:
        return int(self.y.sum())

    @property
    def prevalence(self) -> float:
        return self.cases / self.n


@dataclass(frozen=True)
class Counts:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @classmethod
    def classify(cls, y: ArrayLike, action: ArrayLike) -> Counts:
        actual = truth(y)
        observed = truth(action)
        if actual.shape != observed.shape:
            raise ValueError("decision and endpoint must be paired")
        tn, fp, fn, tp = np.bincount(2 * actual + observed, minlength=4)
        return cls(int(tp), int(fp), int(tn), int(fn))

    @classmethod
    def at(cls, sample: Scores, threshold: float) -> Counts:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("decision threshold outside [0, 1]")
        return cls.classify(sample.y, sample.p >= threshold)

    @property
    def n(self) -> int:
        return self.cases + self.controls

    @property
    def cases(self) -> int:
        return self.true_positive + self.false_negative

    @property
    def controls(self) -> int:
        return self.false_positive + self.true_negative

    @property
    def referrals(self) -> int:
        return self.true_positive + self.false_positive

    def rates(self) -> dict[str, float | None]:
        return {
            "sensitivity": ratio(self.true_positive, self.cases),
            "specificity": ratio(self.true_negative, self.controls),
            "ppv": ratio(self.true_positive, self.referrals),
            "npv": ratio(self.true_negative, self.true_negative + self.false_negative),
            "referrals_per_100": 100 * self.referrals / self.n,
            "prevalence": self.cases / self.n,
        }

    def net_benefit(self, threshold: float) -> float:
        if not 0 < threshold < 1:
            raise ValueError("threshold odds require an interior probability")
        odds = threshold / (1 - threshold)
        return (self.true_positive - self.false_positive * odds) / self.n

    def as_record(self) -> dict[str, float | int | None]:
        return {**asdict(self), **self.rates()}

    def per_thousand(self) -> dict[str, float | None]:
        return {
            "procedures": self.referrals * 1000 / self.n,
            "found": self.true_positive * 1000 / self.n,
            "missed_percent": ratio(self.false_negative * 100, self.cases),
            "yield_percent": ratio(self.true_positive * 100, self.referrals),
            "procedures_per_upgrade": ratio(self.referrals, self.true_positive),
        }


@dataclass(frozen=True)
class Ranking:
    thresholds: Real
    positives: Index
    negatives: Index
    cases: int
    controls: int

    @classmethod
    def from_scores(cls, values: Scores) -> Ranking:
        if values.cases in {0, values.n}:
            raise ValueError("discrimination requires cases and controls")
        order = np.argsort(-values.p, kind="stable")
        scores = values.p[order]
        last = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), scores.size - 1]
        positives = np.cumsum(values.y[order])[last]
        negatives = last + 1 - positives
        return cls(scores[last], positives, negatives, values.cases, values.n - values.cases)

    @property
    def roc_area(self) -> float:
        tp = np.r_[0.0, self.positives / self.cases]
        fp = np.r_[0.0, self.negatives / self.controls]
        return float(np.trapezoid(tp, fp))

    @property
    def average_precision(self) -> float:
        precision = self.positives / (self.positives + self.negatives)
        recall_increment = np.diff(self.positives, prepend=0) / self.cases
        return float(precision @ recall_increment)

    def staircase(self) -> dict[str, list[float]]:
        return {
            "threshold": self.thresholds.tolist(),
            "sensitivity": (self.positives / self.cases).tolist(),
            "false_positive_rate": (self.negatives / self.controls).tolist(),
            "precision": (self.positives / (self.positives + self.negatives)).tolist(),
        }


def area_pair(values: Scores) -> tuple[float, float]:
    rank = Ranking.from_scores(values)
    return rank.roc_area, rank.average_precision


def decision_curve(sample: Scores, thresholds: tuple[float, ...]) -> list[dict[str, float]]:
    output = []
    for threshold in thresholds:
        table = Counts.at(sample, threshold)
        odds = threshold / (1.0 - threshold)
        output.append(
            {
                "threshold": threshold,
                "model": table.net_benefit(threshold),
                "all": sample.prevalence - (1 - sample.prevalence) * odds,
                "none": 0.0,
            }
        )
    return output

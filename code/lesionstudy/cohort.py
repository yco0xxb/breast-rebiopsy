from __future__ import annotations

import calendar
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

import numpy as np

from .contracts import (
    ACCRUAL_START,
    DEVELOPMENT,
    EXTERNAL,
    GUIDANCE,
    LEVELS,
    REGIONS,
    STRATA,
    TEMPORAL_START,
    WINDOW_START,
    between,
    boolean,
    choice,
    day,
    key,
    rows,
    unique,
)


@dataclass(frozen=True)
class Lesion:
    lesion: str
    subject: str
    site: str
    biopsy: date
    histology: str
    guidance: str
    age: float
    density: str
    size_mm: float
    outcome: str
    last_contact: date
    finding_date: date | None
    linked: bool
    early_unrelated: bool
    equivocal: bool

    @classmethod
    def parse(cls, row: dict[str, str]) -> Lesion:
        item = cls(
            key(row["lesion"], "lesion"),
            key(row["subject"], "subject"),
            choice(row["site"], REGIONS, "site"),
            day(row["biopsy"], "biopsy"),
            choice(row["histology"], STRATA, "histology"),
            choice(row["guidance"], GUIDANCE, "guidance"),
            between(row["age"], "age", 0, 125),
            choice(row["density"], tuple("ABCD"), "density"),
            between(row["size_mm"], "size_mm", 0.000001, 1000),
            choice(row["outcome"], LEVELS, "outcome"),
            day(row["last_contact"], "last_contact"),
            day(row["finding_date"], "finding_date") if row["finding_date"] else None,
            boolean(row["linked"], "linked"),
            boolean(row["early_unrelated"], "early_unrelated"),
            boolean(row["equivocal"], "equivocal"),
        )
        if not ACCRUAL_START <= item.biopsy < WINDOW_START:
            raise ValueError("biopsy outside retrospective accrual")
        if item.last_contact < item.biopsy:
            raise ValueError("follow-up ends before biopsy")
        if item.finding_date and not item.biopsy <= item.finding_date <= item.last_contact:
            raise ValueError("finding outside observed follow-up")
        if item.outcome != LEVELS[0] and item.finding_date is None:
            raise ValueError("malignant outcome needs a date")
        return item

    @property
    def followup_limit(self) -> date:
        year = self.biopsy.year + 1
        last = calendar.monthrange(year, self.biopsy.month)[1]
        return self.biopsy.replace(year=year, day=min(last, self.biopsy.day))

    @property
    def observed(self) -> bool:
        if self.last_contact >= self.followup_limit:
            return True
        return bool(self.finding_date and self.finding_date <= self.followup_limit and self.linked)

    @property
    def target(self) -> int:
        if not self.observed:
            raise ValueError("endpoint not observed")
        if not self.linked or self.finding_date is None or self.finding_date > self.followup_limit:
            return 0
        return LEVELS.index(self.outcome)

    @property
    def partition(self) -> str:
        if self.site in EXTERNAL:
            return "external"
        if self.biopsy < TEMPORAL_START:
            return "development"
        return "temporal"

    @property
    def clinical(self) -> tuple[float, float, float]:
        return self.age, float("ABCD".index(self.density)), self.size_mm


@dataclass(frozen=True)
class Cohort:
    lesions: tuple[Lesion, ...]
    incomplete: int

    @classmethod
    def read(cls, path: Path) -> Cohort:
        names = [field.name for field in fields(Lesion)]
        candidates = tuple(Lesion.parse(row) for row in rows(path, names))
        unique((item.lesion for item in candidates), "index lesion")
        eligible = tuple(item for item in candidates if item.observed)
        if not eligible:
            raise ValueError("no eligible lesions with observed endpoints")
        partitions: dict[str, set[str]] = defaultdict(set)
        for item in eligible:
            partitions[item.subject].add(item.partition)
        if any(len(value) != 1 for value in partitions.values()):
            raise ValueError("subject crosses analysis sets; resolve in the cohort manifest")
        return cls(eligible, len(candidates) - len(eligible))

    def subset(self, name: str) -> tuple[Lesion, ...]:
        choice(name, ("development", "temporal", "external"), "analysis set")
        return tuple(item for item in self.lesions if item.partition == name)

    def flow(self) -> dict[str, object]:
        return {
            "assessed": len(self.lesions) + self.incomplete,
            "insufficient_followup": self.incomplete,
            "eligible": len(self.lesions),
            "partitions": dict(Counter(item.partition for item in self.lesions)),
            "subjects": len({item.subject for item in self.lesions}),
        }


@dataclass(frozen=True)
class Fold:
    train: tuple[Lesion, ...]
    validation: tuple[Lesion, ...]

    def check(self) -> None:
        if not self.train or not self.validation:
            raise ValueError("both fold partitions must contain lesions")
        train_sites = {item.site for item in self.train}
        valid_sites = {item.site for item in self.validation}
        if train_sites & valid_sites:
            raise ValueError("hospital leakage into validation")
        if not train_sites.union(valid_sites) <= DEVELOPMENT:
            raise ValueError("held-out hospital in model selection")
        if any(item.partition != "development" for item in self.train + self.validation):
            raise ValueError("temporal hold-out in model selection")
        if {item.subject for item in self.train} & {item.subject for item in self.validation}:
            raise ValueError("subject leakage into validation")


def hospital_folds(lesions: Sequence[Lesion], count: int) -> tuple[Fold, ...]:
    sizes = Counter(item.site for item in lesions)
    if not 2 <= count <= len(sizes):
        raise ValueError(f"{count} disjoint hospital folds requested for {len(sizes)} development sites")
    assignments: list[list[str]] = [[] for _ in range(count)]
    totals = [0] * count
    for site in sorted(sizes, key=lambda value: (-sizes[value], value)):
        smallest = totals.index(min(totals))
        assignments[smallest].append(site)
        totals[smallest] += sizes[site]
    folds = []
    for held in assignments:
        fold = Fold(
            tuple(item for item in lesions if item.site not in held),
            tuple(item for item in lesions if item.site in held),
        )
        fold.check()
        folds.append(fold)
    return tuple(folds)


@dataclass(frozen=True)
class ClinicalScale:
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def fit(cls, train: Sequence[Lesion]) -> ClinicalScale:
        if not train or any(item.partition != "development" for item in train):
            raise ValueError("fit covariate scaling on development training rows")
        values = np.array([item.clinical for item in train], dtype=float)
        deviation = values.std(axis=0)
        deviation[deviation == 0] = 1.0
        return cls(tuple(values.mean(axis=0)), tuple(deviation))

    def transform(self, lesion: Lesion) -> list[float]:
        return [(x - m) / s for x, m, s in zip(lesion.clinical, self.mean, self.scale, strict=True)]

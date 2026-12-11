from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import calibration_panel, fit_logistic_calibration
from .cohort import Cohort, Lesion
from .contracts import DECISIONS, OPERATING_POINT, REGIONS, between, boolean, groups, key, ratio, rows, unique
from .discrimination import Counts, Real, Scores, area_pair, decision_curve
from .uncertainty import comparison_family, site_intervals


@dataclass(frozen=True)
class StrategyRecord:
    lesion: str
    risk: float
    usual_repeat: bool
    usual_found: bool
    access: str
    vendor: str


@dataclass(frozen=True)
class AnalysisSet:
    lesions: tuple[Lesion, ...]
    strategy: tuple[StrategyRecord, ...]
    competitors: dict[str, Real]

    def __post_init__(self) -> None:
        if not self.lesions or len(self.lesions) != len(self.strategy):
            raise ValueError("analysis set needs one observation per lesion")
        keys = unique((item.lesion for item in self.lesions), "analysis lesion")
        if len({item.partition for item in self.lesions}) != 1:
            raise ValueError("mixed retrospective analysis partitions")
        for item, observation in zip(self.lesions, self.strategy, strict=True):
            if observation.lesion != item.lesion:
                raise ValueError("lesion and score order differ")
            if observation.usual_found and (not observation.usual_repeat or item.target == 0):
                raise ValueError("usual-care detection requires a repeat procedure and upgrade")
        if any(array.shape != (len(keys),) for array in self.competitors.values()):
            raise ValueError("comparator scores do not cover the same lesions")

    @classmethod
    def read(cls, cohort: Cohort, partition: str, path: Path) -> AnalysisSet:
        columns = ("lesion", "risk", "usual_repeat", "usual_found", "access", "vendor")
        data = rows(path, columns)
        unique((row["lesion"] for row in data), "scored lesion")
        by_key = {row["lesion"]: row for row in data}
        lesions = cohort.subset(partition)
        if set(by_key) != {item.lesion for item in lesions}:
            raise ValueError("score file must cover precisely the requested partition")
        ordered = [by_key[item.lesion] for item in lesions]
        observations = tuple(
            StrategyRecord(
                row["lesion"],
                between(row["risk"], "risk", 0, 1),
                boolean(row["usual_repeat"], "usual_repeat"),
                boolean(row["usual_found"], "usual_found"),
                key(row["access"], "access group"),
                key(row["vendor"], "vendor code"),
            )
            for row in ordered
        )
        alternatives = {}
        for field in data[0]:
            if field.startswith("risk_"):
                name = key(field[5:], "comparator")
                alternatives[name] = np.asarray([between(row[field], field, 0, 1) for row in ordered])
        return cls(lesions, observations, alternatives)

    @property
    def scores(self) -> Scores:
        return Scores.pair([x.target > 0 for x in self.lesions], [x.risk for x in self.strategy])

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(x.site for x in self.lesions)


def describe(items: Sequence[Lesion]) -> dict[str, object]:
    if not items:
        raise ValueError("empty cohort summary")
    ages = np.array([item.age for item in items])
    upgrades = sum(item.target > 0 for item in items)
    return {
        "lesions": len(items),
        "subjects": len({x.subject for x in items}),
        "mean_age": float(ages.mean()),
        "sd_age": float(ages.std(ddof=1)) if len(ages) > 1 else None,
        "upgrades": upgrades,
        "prevalence": upgrades / len(items),
        "guidance": dict(Counter(x.guidance for x in items)),
        "histology": dict(Counter(x.histology for x in items)),
        "density": dict(Counter(x.density for x in items)),
        "median_followup_days": float(np.median([(x.last_contact - x.biopsy).days for x in items])),
        "early_unrelated": sum(x.early_unrelated for x in items),
        "equivocal": sum(x.equivocal for x in items),
    }


def baseline_table(cohort: Cohort) -> dict[str, object]:
    by_site = groups([item.site for item in cohort.lesions])
    strata = groups([item.histology for item in cohort.lesions])
    return {
        "pooled": describe(cohort.lesions),
        "site": {k: describe([cohort.lesions[i] for i in idx]) for k, idx in by_site.items()},
        "stratum": {k: describe([cohort.lesions[i] for i in idx]) for k, idx in strata.items()},
        "flow": cohort.flow(),
    }


def performance(sample: Scores) -> dict[str, object]:
    both = 0 < sample.cases < sample.n
    roc, pr = area_pair(sample) if both else (None, None)
    return {
        "n": sample.n,
        "cases": sample.cases,
        "auroc": roc,
        "auprc": pr,
        **Counts.at(sample, OPERATING_POINT).as_record(),
    }


def pathway_table(study: AnalysisSet) -> dict[str, object]:
    score = study.scores
    procedures = sum(x.usual_repeat for x in study.strategy)
    found = sum(x.usual_found for x in study.strategy)
    usual = {
        "procedures": 1000 * procedures / score.n,
        "found": 1000 * found / score.n,
        "missed_percent": ratio(100 * (score.cases - found), score.cases),
        "yield_percent": ratio(100 * found, procedures),
        "procedures_per_upgrade": ratio(procedures, found),
    }
    model = {}
    for threshold in (0.20, 0.35):
        table = Counts.at(score, threshold)
        result = table.per_thousand()
        result["additional_procedures_per_additional_detection"] = ratio(
            table.referrals - procedures, table.true_positive - found
        )
        model[str(threshold)] = result
    return {"usual_care": usual, "score_only": model}


def subgroup_panel(study: AnalysisSet) -> dict[str, object]:
    selectors = {
        "site": study.sites,
        "region": tuple(REGIONS[x.site] for x in study.lesions),
        "age": tuple(
            "under50" if x.age < 50 else "65plus" if x.age >= 65 else "50to64" for x in study.lesions
        ),
        "density": tuple(x.density for x in study.lesions),
        "dense": tuple("dense" if x.density in "CD" else "non_dense" for x in study.lesions),
        "histology": tuple(x.histology for x in study.lesions),
        "guidance": tuple(x.guidance for x in study.lesions),
        "access": tuple(x.access for x in study.strategy),
        "vendor": tuple(x.vendor for x in study.strategy),
    }
    sample = study.scores
    results: dict[str, object] = {}
    for axis, names in selectors.items():
        table = {}
        for name, indices in groups(names).items():
            subset = sample.choose(indices)
            table[name] = {**performance(subset), "calibration_slope": fit_logistic_calibration(subset).slope}
        results[axis] = table
    return results


def endpoint_sensitivity(study: AnalysisSet) -> dict[str, object]:
    base = study.scores
    fixed_risk = base.p
    stable = [i for i, row in enumerate(study.lesions) if not row.equivocal]
    usual = [i for i, row in enumerate(study.lesions) if not row.early_unrelated]
    worst = [row.equivocal or row.target > 0 for row in study.lesions]
    invasive = [row.target == 2 for row in study.lesions]
    return {
        "primary": performance(base),
        "equivocal_as_upgrade": performance(Scores.pair(worst, fixed_risk)),
        "engineering_exclude_equivocal": performance(base.choose(stable)) if stable else None,
        "engineering_exclude_early_unrelated": performance(base.choose(usual)) if usual else None,
        "engineering_invasive_only": performance(Scores.pair(invasive, fixed_risk)),
    }


def comparison_table(study: AnalysisSet, repeats: int, seed: int) -> dict[str, object]:
    primary = study.scores
    models = {"adapted": primary}
    for name, probability in study.competitors.items():
        if name in models:
            raise ValueError("comparator name collides with primary model")
        models[name] = Scores.pair(primary.y, probability)
    report = {}
    clustered = len(set(study.sites)) >= 2
    for name, score in models.items():
        intervals = (
            site_intervals(score, study.sites, repeats, seed, with_calibration=name == "adapted")
            if clustered
            else None
        )
        report[name] = {
            **performance(score),
            "site_intervals": intervals,
            "decision_curve": decision_curve(score, DECISIONS),
        }
    paired = (
        comparison_family(primary, study.competitors)
        if study.competitors and min(primary.cases, primary.n - primary.cases) >= 2
        else []
    )
    return {"methods": report, "paired_differences": paired, "full_nine_comparisons": len(paired) == 9}


def primary_criterion(area: float | None, slope: float | None) -> dict[str, object]:
    return {
        "auroc_threshold": 0.80,
        "slope_band": [0.85, 1.15],
        "auroc_margin": None if area is None else area - 0.80,
        "meets_joint_criterion": (
            None if area is None or slope is None else area >= 0.80 and 0.85 <= slope <= 1.15
        ),
    }


def analyse(study: AnalysisSet, repeats: int, seed: int) -> dict[str, object]:
    result: dict[str, object] = {
        "analysis_set": study.lesions[0].partition,
        "comparison": comparison_table(study, repeats, seed),
        "calibration": calibration_panel(study.scores),
        "procedure_yield": pathway_table(study),
        "subgroups": subgroup_panel(study),
        "outcome_definitions": endpoint_sensitivity(study),
    }
    if study.lesions[0].partition == "external":
        sample = study.scores
        area = area_pair(sample)[0] if 0 < sample.cases < sample.n else None
        result["prespecified_external_criterion"] = primary_criterion(
            area, fit_logistic_calibration(sample).slope
        )
    return result

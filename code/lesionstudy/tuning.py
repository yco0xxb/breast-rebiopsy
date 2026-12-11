from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .contracts import between, confined, key, read_json, rows, unique


@dataclass(frozen=True)
class Candidate:
    arm: str
    setting: str
    seeds: tuple[int, ...]
    held_sites: tuple[tuple[str, ...], ...]
    validation_area: float
    cohort_hash: str
    epochs: int
    patience: int
    batch: int

    @classmethod
    def load(cls, arm: str, setting: str, path: Path) -> Candidate:
        report = read_json(path)
        if not report["development_only"] or report["variant"] != arm:
            raise ValueError("search candidate must be a matching development experiment")
        runs = report["runs"]
        if not runs:
            raise ValueError("candidate contains no trained initializations")
        seeds = tuple(sorted(unique((row["seed"] for row in runs), "candidate initialization")))
        estimates = []
        partitions = []
        for row in runs:
            estimates.append(between(row["cross_validated_auprc"], "out-of-fold precision-recall area", 0, 1))
            hospitals = tuple(sorted(tuple(sorted(p["held_sites"])) for p in row["partitions"]))
            unique((site for fold in hospitals for site in fold), "held site")
            if not hospitals or any(not fold for fold in hospitals):
                raise ValueError("candidate has an empty validation fold")
            partitions.append(hospitals)
        if any(sites != partitions[0] for sites in partitions):
            raise ValueError("hospital folding changed across initializations")
        training = report["optimization"]
        return cls(
            arm,
            setting,
            seeds,
            partitions[0],
            median(estimates),
            report["development_manifest"],
            training["epochs"],
            training["patience"],
            training["batch"],
        )


def select_candidates(index: Path) -> dict[str, Any]:
    specifications = rows(index, ("arm", "setting", "selection"))
    unique(((r["arm"], r["setting"]) for r in specifications), "candidate setting within arm")
    candidates = []
    for row in specifications:
        arm = key(row["arm"], "comparison arm")
        setting = key(row["setting"], "candidate")
        source = confined(index.parent, row["selection"])
        candidates.append(Candidate.load(arm, setting, source))
    reference = candidates[0]
    by_arm: dict[str, list[Candidate]] = {}
    for item in candidates:
        if item.seeds != reference.seeds or item.held_sites != reference.held_sites:
            raise ValueError("compared candidates require identical seeds and held hospitals")
        if item.cohort_hash != reference.cohort_hash:
            raise ValueError("cohort manifests differ across search arms")
        if (item.epochs, item.patience, item.batch) != (
            reference.epochs,
            reference.patience,
            reference.batch,
        ):
            raise ValueError("optimization budgets differ across search arms")
        by_arm.setdefault(item.arm, []).append(item)
    budgets = {len(values) for values in by_arm.values()}
    if len(budgets) != 1:
        raise ValueError("candidate search budgets differ across arms")
    winners = {}
    for arm, values in by_arm.items():
        ranked = sorted(values, key=lambda item: (-item.validation_area, item.setting))
        winner = ranked[0]
        winners[arm] = {
            "setting": winner.setting,
            "median_development_auprc": winner.validation_area,
            "evaluated": len(ranked),
            "development_candidates": [
                {"setting": item.setting, "auprc": item.validation_area} for item in ranked
            ],
        }
    return {
        "criterion": "median out-of-fold average precision",
        "tie_rule": "lexicographic candidate name",
        "seeds": reference.seeds,
        "held_hospitals": reference.held_sites,
        "development_manifest": reference.cohort_hash,
        "selections": winners,
    }

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .adapt import HeldOut, fit
from .cohort import Cohort, hospital_folds
from .comparators import Description, tabular_fit
from .contracts import atomic_json, read_json, unique
from .discrimination import Scores, area_pair
from .examination import read_planes
from .parallel import ProcessGroup
from .runstate import fold_fingerprint, run_identity
from .settings import Design


def aggregate_folds(records: list[HeldOut]) -> dict[str, float]:
    unique((x.lesion for x in records), "out-of-fold lesion")
    sample = Scores.pair([r.level > 0 for r in records], [r.risk for r in records])
    roc, pr = area_pair(sample)
    return {"lesions": sample.n, "cross_validated_auroc": roc, "cross_validated_auprc": pr}


def run_adaptation(
    root: Path,
    settings: Path,
    overrides: list[str],
    variant: str,
    encoder: Path,
    checksum: str,
    output: Path,
    group: ProcessGroup,
    resume: bool,
) -> None:
    design = Design.load(settings, overrides).experiment(variant)
    cohort = Cohort.read(root / "lesions.csv")
    development = cohort.subset("development")
    folds = hospital_folds(development, design.optimization.folds)
    planes = read_planes(root)
    fingerprints = [fold_fingerprint(fold, planes) for fold in folds]
    results = []
    for seed in design.optimization.seeds:
        out_of_fold = []
        partitions = []
        for index, fold in enumerate(folds):
            destination = output / variant / f"init-{seed}" / f"hospital-fold-{index+1}.pt"
            result = fit(
                fold,
                planes,
                design,
                seed,
                encoder,
                checksum,
                fingerprints[index],
                destination,
                group,
                resume,
                variant,
            )
            out_of_fold.extend(result.predictions)
            partitions.append(
                {
                    "held_sites": sorted({x.site for x in fold.validation}),
                    "selection": asdict(result.selection),
                    "parameters": result.parameters,
                    "epochs": result.history,
                }
            )
        if {r.lesion for r in out_of_fold} != {r.lesion for r in development}:
            raise ValueError("out-of-fold rows do not partition development cohort")
        results.append({"seed": seed, "partitions": partitions, **aggregate_folds(out_of_fold)})
    if group.primary:
        report = {
            "development_manifest": hashlib.sha256("".join(fingerprints).encode()).hexdigest(),
            "optimization": asdict(design.optimization),
            "development_protocol": run_identity(
                design, variant + checksum, "".join(fingerprints), 0, 1, "selection"
            ),
            "variant": variant,
            "development_only": True,
            "folds": len(folds),
            "runs": results,
            "median_auroc": float(np.median([r["cross_validated_auroc"] for r in results])),
            "median_auprc": float(np.median([r["cross_validated_auprc"] for r in results])),
        }
        atomic_json(output / variant / "selection.json", report)


def structured_experiment(
    root: Path, settings: Path, overrides: list[str], arm: str, output: Path, strength: float
) -> None:
    design = Design.load(settings, overrides)
    cohort = Cohort.read(root / "lesions.csv")
    descriptions = Description.read(root / "descriptors.csv")
    development = cohort.subset("development")
    labels = {item.lesion: item.target > 0 for item in development}
    folds = hospital_folds(development, design.optimization.folds)
    summaries = []
    for seed in design.optimization.seeds:
        reports = [tabular_fit(fold, descriptions, arm, seed, strength) for fold in folds]
        lesions = [item for report in reports for item in report["lesions"]]
        risks = [item for report in reports for item in report["risks"]]
        unique(lesions, "structured out-of-fold lesion")
        roc, pr = area_pair(Scores.pair([labels[k] for k in lesions], risks))
        summaries.append({"seed": seed, "folds": reports, "auroc": roc, "auprc": pr})
    atomic_json(
        output,
        {
            "arm": arm,
            "complexity": strength,
            "development_only": True,
            "runs": summaries,
            "median_auroc": float(np.median([r["auroc"] for r in summaries])),
            "median_auprc": float(np.median([r["auprc"] for r in summaries])),
        },
    )


def factorial_contrast(directory: Path, single: str, both_off: str) -> dict[str, object]:
    names = ("reference", "no_randomisation", single, both_off)
    reports = [read_json(directory / variant / "selection.json") for variant in names]
    if any(r["variant"] != name or not r["development_only"] for name, r in zip(names, reports, strict=True)):
        raise ValueError("factorial contrast needs matching development experiments")
    lookups = [{row["seed"]: row for row in report["runs"]} for report in reports]
    seeds = set(lookups[0])
    if not seeds or any(set(table) != seeds for table in lookups):
        raise ValueError("factorial arms require paired initialization seeds")
    output = []
    for seed in sorted(seeds):
        arms = [table[seed] for table in lookups]
        partitions = [[p["held_sites"] for p in row["partitions"]] for row in arms]
        if any(part != partitions[0] for part in partitions):
            raise ValueError("factorial arms have incompatible hospital folds")
        a, b, c, d = [float(row["cross_validated_auroc"]) for row in arms]
        output.append(
            {
                "seed": seed,
                "randomisation_with_component": a - b,
                "randomisation_without_component": c - d,
                "interaction": a - b - c + d,
            }
        )
    return {
        "arms": names,
        "paired": output,
        "median_interaction": float(np.median([row["interaction"] for row in output])),
    }

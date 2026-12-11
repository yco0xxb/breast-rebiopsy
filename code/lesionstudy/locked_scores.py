from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

from .cohort import Cohort, Lesion
from .comparators import Description, structured_probabilities
from .contracts import atomic_json, between, confined, key, read_json, rows, unique
from .settings import Design


def read_assessments(file: Path, observations: tuple[Lesion, ...]) -> dict[str, float]:
    data = json.loads(file.read_text())
    if not isinstance(data, list) or not data:
        raise ValueError("expected an array of assessed lesions")
    cases = {item.lesion: item for item in observations}
    unique((row["lesion"] for row in data), "assessment")
    values = {}
    for row in data:
        lesion = cases.get(row["lesion"])
        if lesion is None:
            raise ValueError("foreign lesion in evaluated model output")
        if lesion.site != row["site"] or lesion.target != row["level"]:
            raise ValueError("outcome or hospital changed between evaluation arms")
        values[lesion.lesion] = between(row["risk"], "risk", 0, 1)
    if set(cases) != set(values):
        raise ValueError("model evaluation is incomplete for requested cohort")
    return values


def assemble_scores(study: Path, partition: str, index: Path, output: Path) -> None:
    cohort = Cohort.read(study / "lesions.csv")
    lesions = cohort.subset(partition)
    observation_fields = ("lesion", "usual_repeat", "usual_found", "access", "vendor")
    metadata = rows(study / "pathway.csv", observation_fields)
    ids = unique((row["lesion"] for row in metadata), "pathway record")
    if not {item.lesion for item in lesions} <= ids:
        raise ValueError("pathway file lacks study lesions")
    by_lesion = {row["lesion"]: row for row in metadata}
    columns = read_json(index)
    if "adapted" not in columns:
        raise ValueError("comparison requires the adapted model")
    risks = {}
    for name, relative_file in columns.items():
        key(name, "model name")
        path = confined(index.parent, relative_file)
        title = "risk" if name == "adapted" else f"risk_{name}"
        risks[title] = read_assessments(path, lesions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False, newline="") as stream:
        dest = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=(*observation_fields, *risks))
            writer.writeheader()
            for lesion in lesions:
                row = {k: by_lesion[lesion.lesion][k] for k in observation_fields}
                writer.writerow({**row, **{k: v[lesion.lesion] for k, v in risks.items()}})
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
    try:
        os.replace(dest, output)
    finally:
        dest.unlink(missing_ok=True)


def structured_transport(
    study: Path, design_path: Path, overrides: list[str], selection: Path, output: Path
) -> None:
    report = read_json(selection)
    if report.get("development_only") is not True:
        raise ValueError("structured complexity must be selected within development")
    arm = report["arm"]
    strength = float(report["complexity"])
    design = Design.load(design_path, overrides)
    seeds = unique((value["seed"] for value in report["runs"]), "structured initialization")
    if seeds != set(design.optimization.seeds):
        raise ValueError("evaluation must retain the selected initializations")
    cohort = Cohort.read(study / "lesions.csv")
    train = cohort.subset("development")
    descriptions = Description.read(study / "descriptors.csv")
    for run in report["runs"]:
        keys = [name for fold in run["folds"] for name in fold["lesions"]]
        if unique(keys, "selected development lesion") != {x.lesion for x in train}:
            raise ValueError("structured selection cohort differs from refit population")
    for seed in sorted(seeds):
        for partition in ("temporal", "external"):
            held = cohort.subset(partition)
            estimates = structured_probabilities(train, held, descriptions, arm, seed, strength)
            assessed = [
                {"lesion": item.lesion, "level": item.target, "site": item.site, "risk": probability}
                for item, probability in zip(held, estimates, strict=True)
            ]
            atomic_json(output / f"{partition}-{seed}.json", assessed)

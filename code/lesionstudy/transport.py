from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .adapt import Arithmetic, HeldOut, heldout_rows, optimize_epoch, study_model
from .cohort import ClinicalScale, Cohort, Lesion, hospital_folds
from .contracts import atomic_json, read_json, unique
from .discrimination import Scores
from .examination import Examinations, Plane, collate, read_planes
from .pathology import parameter_inventory
from .retrospective import performance
from .runstate import save_run, set_seed, trainable_state
from .settings import Design
from .uncertainty import site_intervals


@dataclass(frozen=True)
class Budget:
    seed: int
    epochs: int
    hospital_epochs: tuple[int, ...]


def locked_budgets(
    selection: Path, design: Design, variant: str, development: tuple[Lesion, ...]
) -> tuple[Budget, ...]:
    report = read_json(selection)
    if not report["development_only"] or report["variant"] != variant:
        raise ValueError("transport evaluation requires matching development selection")
    folds = hospital_folds(development, design.optimization.folds)
    expected_sites = {tuple(sorted({item.site for item in fold.validation})) for fold in folds}
    runs = report["runs"]
    seeds = unique((row["seed"] for row in runs), "selection initialization")
    if seeds != set(design.optimization.seeds):
        raise ValueError("transport seeds differ from development selection")
    budgets = []
    for run in runs:
        if run["lesions"] != len(development):
            raise ValueError("development cohort size changed")
        reported = run["partitions"]
        observed_sites = unique((tuple(row["held_sites"]) for row in reported), "selection partition")
        if observed_sites != expected_sites:
            raise ValueError("development and transport fold assignments differ")
        epochs = tuple(int(row["selection"]["best_epoch"]) for row in reported)
        if min(epochs) < 1 or max(epochs) > design.optimization.epochs:
            raise ValueError("selection epochs outside adaptation schedule")
        budget = int(np.floor(np.median(epochs) + 0.5))
        budgets.append(Budget(int(run["seed"]), budget, epochs))
    return tuple(budgets)


def transport_summary(records: list[HeldOut], repeats: int, seed: int) -> dict[str, object]:
    unique((row.lesion for row in records), "transport observation")
    sample = Scores.pair([x.level > 0 for x in records], [x.risk for x in records])
    sites = [x.site for x in records]
    estimable = len(set(sites)) >= 2
    return {
        **performance(sample),
        "intervals": site_intervals(sample, sites, repeats, seed) if estimable else None,
        "hospitals": sorted(set(sites)),
    }


def refit_development(
    development: tuple[Lesion, ...],
    planes: dict[str, tuple[Plane, ...]],
    design: Design,
    budget: Budget,
    encoder: Path,
    checksum: str,
    device: torch.device,
    destination: Path,
    variant: str,
) -> tuple[nn.Module, ClinicalScale, list[float]]:
    if any(row.partition != "development" for row in development):
        raise ValueError("refit must only receive development lesions")
    if destination.exists():
        raise FileExistsError("refit state already exists")
    scale = ClinicalScale.fit(development)
    set_seed(budget.seed)
    network = study_model(design, variant, encoder, checksum).to(device)
    dataset = Examinations(development, planes, design.canvas, scale, design.exposure)
    loader = DataLoader(
        dataset,
        shuffle=True,
        batch_size=design.optimization.batch,
        num_workers=design.optimization.workers,
        collate_fn=collate,
    )
    tune = [p for p in network.parameters() if p.requires_grad]
    optimizer = AdamW(tune, lr=design.optimization.lr, weight_decay=design.optimization.weight_decay)
    schedule = CosineAnnealingLR(optimizer, T_max=design.optimization.epochs)
    arithmetic = Arithmetic(device, design.optimization.precision)
    losses = []
    for _ in range(budget.epochs):
        training = optimize_epoch(network, loader, optimizer, arithmetic)
        losses.append(training.average)
        schedule.step()
    save_run(
        destination,
        {
            "format": 1,
            "seed": budget.seed,
            "budget": asdict(budget),
            "design": asdict(design),
            "encoder_sha256": checksum,
            "parameters": parameter_inventory(network),
            "fitted": trainable_state(network),
            "clinical_scale": {"mean": list(map(float, scale.mean)), "scale": list(map(float, scale.scale))},
        },
    )
    return network, scale, losses


def evaluate_transport(
    study: Path,
    design_file: Path,
    overrides: list[str],
    variant: str,
    selection: Path,
    encoder: Path,
    checksum: str,
    device: torch.device,
    repeats: int,
    output: Path,
) -> None:
    design = Design.load(design_file, overrides).experiment(variant)
    cohort = Cohort.read(study / "lesions.csv")
    planes = read_planes(study)
    development = cohort.subset("development")
    splits = {name: cohort.subset(name) for name in ("temporal", "external")}
    if not all(splits.values()):
        raise ValueError("transport analysis requires temporal and external lesions")
    budgets = locked_budgets(selection, design, variant, development)
    from .runstate import fold_fingerprint, run_identity

    selected = read_json(selection)
    folds = hospital_folds(development, design.optimization.folds)
    fingerprints = [fold_fingerprint(fold, planes) for fold in folds]
    expected = run_identity(design, variant + checksum, "".join(fingerprints), 0, 1, "selection")
    if selected.get("development_protocol") != expected:
        raise ValueError("selection and refit require identical development inputs, encoder and design")
    records: list[dict[str, Any]] = []
    for budget in budgets:
        path = output / f"refit-{budget.seed}.pt"
        network, scale, losses = refit_development(
            development, planes, design, budget, encoder, checksum, device, path, variant
        )
        arithmetic = Arithmetic(device, design.optimization.precision)
        analyses = {}
        for name, lesions in splits.items():
            data = Examinations(lesions, planes, design.canvas, scale)
            loader = DataLoader(data, batch_size=design.optimization.batch, shuffle=False, collate_fn=collate)
            readings = heldout_rows(network, loader, arithmetic)
            analyses[name] = transport_summary(readings, repeats, budget.seed)
            atomic_json(output / f"{name}-{budget.seed}.json", [asdict(item) for item in readings])
        records.append(
            {"seed": budget.seed, "refit_epochs": budget.epochs, "train_nll": losses, "analysis": analyses}
        )
    medians = {}
    for name in splits:
        metrics = {}
        for metric in ("auroc", "auprc", "sensitivity", "specificity", "ppv", "npv"):
            values = [row["analysis"][name][metric] for row in records]
            metrics[metric] = float(np.median(values)) if all(v is not None for v in values) else None
        medians[name] = metrics
    atomic_json(
        output / "transport.json", {"variant": variant, "initializations": records, "medians": medians}
    )

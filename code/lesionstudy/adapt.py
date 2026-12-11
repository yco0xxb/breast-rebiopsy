from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, cast

import torch
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .cohort import ClinicalScale, Fold
from .comparators import comparison_image_model
from .discrimination import Ranking, Scores
from .examination import ExamBatch, Examinations, Observation, Plane, collate
from .parallel import ProcessGroup
from .pathology import LesionNetwork, encoder_from_file, parameter_inventory, pathology_loss, upgrade_score
from .runstate import (
    Selection,
    apply_state,
    load_run,
    restore_rng,
    rng_state,
    run_identity,
    save_run,
    set_seed,
    trainable_state,
)
from .settings import Design


@dataclass(frozen=True)
class EpochLoss:
    total: float
    lesions: int
    steps: int

    @property
    def average(self) -> float:
        return self.total / self.lesions


@dataclass(frozen=True)
class HeldOut:
    lesion: str
    site: str
    level: int
    risk: float


class Arithmetic:
    def __init__(self, device: torch.device, precision: str) -> None:
        if precision == "float16" and device.type != "cuda":
            raise ValueError("float16 training requires CUDA")
        self.device = device
        self.dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
            precision
        ]
        self.scaler = GradScaler("cuda", enabled=precision == "float16")

    def context(self) -> Any:
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(self.device.type, self.dtype)


def optimize_epoch(
    model: nn.Module,
    loader: DataLoader[Observation],
    optimizer: AdamW,
    arithmetic: Arithmetic,
) -> EpochLoss:
    model.train()
    total = 0.0
    seen = 0
    steps = 0
    for raw in loader:
        batch: ExamBatch = raw.to(arithmetic.device)
        optimizer.zero_grad(set_to_none=True)
        with arithmetic.context():
            log_mass = model(batch)
            loss = pathology_loss(log_mass.float(), batch.target)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite pathology loss")
        backward = cast(Callable[[], None], arithmetic.scaler.scale(loss).backward)
        backward()
        if not arithmetic.scaler.is_enabled():
            finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if not finite:
                raise FloatingPointError("nonfinite adaptation gradient")
        before = arithmetic.scaler.get_scale()
        arithmetic.scaler.step(optimizer)
        arithmetic.scaler.update()
        steps += int(arithmetic.scaler.get_scale() >= before)
        total += float(loss.detach()) * len(batch.lesions)
        seen += len(batch.lesions)
    if steps == 0:
        raise ValueError("no optimizer updates during epoch")
    return EpochLoss(total, seen, steps)


@torch.no_grad()
def heldout_rows(model: nn.Module, loader: DataLoader[Observation], arithmetic: Arithmetic) -> list[HeldOut]:
    model.eval()
    records = []
    for raw in loader:
        batch: ExamBatch = raw.to(arithmetic.device)
        with arithmetic.context():
            score = upgrade_score(model(batch).float())
        for lesion, site, value, level in zip(
            batch.lesions, batch.sites, score.tolist(), batch.target.tolist(), strict=True
        ):
            records.append(HeldOut(lesion, site, level, value))
    return records


def validation_measure(records: list[HeldOut]) -> float:
    unique = {item.lesion for item in records}
    if len(unique) != len(records):
        raise ValueError("duplicate lesion in validation")
    paired = Scores.pair([item.level > 0 for item in records], [item.risk for item in records])
    return Ranking.from_scores(paired).average_precision


@dataclass(frozen=True)
class FitResult:
    selection: Selection
    predictions: list[HeldOut]
    parameters: dict[str, int]
    history: list[dict[str, float]]


def study_model(design: Design, variant: str, encoder_file: Path, encoder_hash: str) -> nn.Module:
    encoder = None
    if variant not in {"resnet50", "imagenet_vit"}:
        encoder = encoder_from_file(
            encoder_file, encoder_hash, design.optimization.require_reported_encoder_size
        )
        if variant != "linear_probe":
            return LesionNetwork(encoder, design.task)
    return comparison_image_model(
        variant, encoder, design.task, encoder_file, encoder_hash, design.canvas.height, design.canvas.width
    )


def fit(
    fold: Fold,
    planes: dict[str, tuple[Plane, ...]],
    design: Design,
    seed: int,
    encoder_file: Path,
    encoder_hash: str,
    data_hash: str,
    destination: Path,
    group: ProcessGroup,
    resume: bool = False,
    variant: str = "reference",
) -> FitResult:
    fold.check()
    settings = design.optimization
    batch = group.local_batch(settings.batch)
    identity = run_identity(design, variant + encoder_hash, data_hash, seed, group.size, group.device.type)
    if destination.exists() and not resume:
        raise FileExistsError("run file exists; select resume or a new output directory")
    set_seed(seed)
    scale = ClinicalScale.fit(fold.train)
    development = Examinations(fold.train, planes, design.canvas, scale, design.exposure)
    validation = Examinations(fold.validation, planes, design.canvas, scale)
    sampler: DistributedSampler[Observation] = DistributedSampler(
        development, group.size, group.rank, shuffle=True, seed=seed
    )
    train_loader = DataLoader(
        development, batch_size=batch, sampler=sampler, collate_fn=collate, num_workers=settings.workers
    )
    valid_subset = Subset(validation, group.validation_indices(len(validation)))
    valid_loader = DataLoader(
        valid_subset, batch_size=batch, collate_fn=collate, num_workers=settings.workers
    )
    model = study_model(design, variant, encoder_file, encoder_hash)
    model.to(group.device)
    wrapped = group.wrap(model)
    arithmetic = Arithmetic(group.device, settings.precision)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=settings.lr, weight_decay=settings.weight_decay
    )
    schedule = CosineAnnealingLR(optimizer, T_max=settings.epochs)
    selection = Selection()
    best: dict[str, Tensor] = {}
    predictions: list[HeldOut] = []
    history: list[dict[str, float]] = []
    set_seed(seed + group.rank)
    if resume and destination.exists():
        state = load_run(destination, identity)
        apply_state(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        arithmetic.scaler.load_state_dict(state["scaler"])
        selection = Selection(**state["selection"])
        predictions = [HeldOut(**record) for record in state["predictions"]]
        history = state["history"]
        best = state["best"]
        restore_rng(state["rng"][group.rank], group.device)
    while selection.epoch < settings.epochs and selection.stale < settings.patience:
        sampler.set_epoch(selection.epoch)
        lr = float(optimizer.param_groups[0]["lr"])
        training = optimize_epoch(wrapped, train_loader, optimizer, arithmetic)
        totals = group.gather(training)
        selection.updates += training.steps
        records = [
            item for part in group.gather(heldout_rows(model, valid_loader, arithmetic)) for item in part
        ]
        if {r.lesion for r in records} != {r.lesion for r in fold.validation}:
            raise ValueError("validation coverage differs from fold assignment")
        area = validation_measure(records)
        if selection.observe(area):
            best = trainable_state(model)
            predictions = records
        schedule.step()
        history.append(
            {
                "epoch": selection.epoch,
                "learning_rate": lr,
                "training_nll": sum(t.total for t in totals) / sum(t.lesions for t in totals),
                "validation_auprc": area,
            }
        )
        generators = group.gather(rng_state(group.device))
        if group.primary:
            save_run(
                destination,
                {
                    "format": 1,
                    "identity": identity,
                    "seed": seed,
                    "model": trainable_state(model),
                    "best": best,
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "scaler": arithmetic.scaler.state_dict(),
                    "selection": asdict(selection),
                    "predictions": [asdict(row) for row in predictions],
                    "history": history,
                    "rng": generators,
                    "clinical_scale": {
                        "mean": list(map(float, scale.mean)),
                        "scale": list(map(float, scale.scale)),
                    },
                },
            )
    apply_state(model, best)
    return FitResult(selection, predictions, parameter_inventory(model), history)

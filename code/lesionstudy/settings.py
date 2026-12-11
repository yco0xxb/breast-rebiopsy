from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from .acquisition import AcquisitionRanges
from .examination import Canvas
from .pathology import TaskShape


@dataclass(frozen=True)
class Optimization:
    epochs: int
    batch: int
    patience: int
    lr: float
    weight_decay: float
    workers: int
    precision: str
    folds: int
    seeds: tuple[int, ...]
    require_reported_encoder_size: bool

    def __post_init__(self) -> None:
        if min(self.epochs, self.batch, self.patience) < 1 or self.folds < 2 or self.workers < 0:
            raise ValueError("invalid optimization count")
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("initialization seeds must be distinct nonnegative integers")
        if not 0 < self.lr < 1 or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("invalid AdamW settings")
        if self.precision not in {"float32", "bfloat16", "float16"}:
            raise ValueError("unknown training precision")


@dataclass(frozen=True)
class Design:
    canvas: Canvas
    task: TaskShape
    exposure: AcquisitionRanges
    optimization: Optimization

    @classmethod
    def load(cls, path: Path, overrides: list[str] | None = None) -> Design:
        base = OmegaConf.load(path)
        OmegaConf.set_struct(base, True)
        if overrides:
            base = OmegaConf.merge(base, OmegaConf.from_dotlist(overrides))
        config = OmegaConf.to_container(base, resolve=True)
        if not isinstance(config, dict) or set(config) != {"canvas", "task", "exposure", "optimization"}:
            raise ValueError("invalid design sections")

        def section(name: str) -> dict[str, Any]:
            obj = config[name]
            if not isinstance(obj, dict):
                raise ValueError(f"invalid {name} section")
            return dict(obj)

        opt = section("optimization")
        opt["seeds"] = tuple(opt["seeds"])
        return cls(
            Canvas(**section("canvas")),
            TaskShape(**section("task")),
            AcquisitionRanges(**section("exposure")),
            Optimization(**opt),
        )

    def experiment(self, variant: str) -> Design:
        if variant in {"linear_probe", "resnet50", "imagenet_vit"}:
            return self
        return self.contrast(variant)

    def contrast(self, variant: str) -> Design:
        changes: dict[str, dict[str, Any]] = {
            "reference": {},
            "binary_pathology": {"ordinal": False},
            "two_experts": {"experts": 2},
            "no_clinical": {"clinical": False},
            "no_stratum": {"histology": False},
            "single_adapter": {"experts": 1, "routes": 1},
            "no_randomisation": {},
            "no_stratum_no_randomisation": {"histology": False},
            "single_no_randomisation": {"experts": 1, "routes": 1},
            "single_low_rank_no_randomisation": {"experts": 1, "routes": 1, "adaptation": "low_rank"},
            "full_tuning": {"adaptation": "full"},
        }
        if variant not in changes:
            raise ValueError("unknown study contrast")
        task = replace(self.task, **changes[variant])
        randomisation = self.exposure
        if variant.endswith("no_randomisation"):
            randomisation = replace(randomisation, strength=0.0)
        return replace(self, task=task, exposure=randomisation)

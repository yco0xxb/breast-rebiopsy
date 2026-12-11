from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .cohort import Fold
from .contracts import digest
from .examination import Plane
from .settings import Design


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def rng_state(device: torch.device) -> dict[str, Any]:
    algo, keys, position, cached, gaussian = np.random.get_state(legacy=True)
    return {
        "python": random.getstate(),
        "numpy": (algo, np.asarray(keys).tolist(), position, cached, gaussian),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: Mapping[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    alg, keys, pos, cached, gauss = state["numpy"]
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, cached, gauss))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError("saved run lacks CUDA generator state")
        torch.cuda.set_rng_state(state["cuda"], device)


def fold_fingerprint(fold: Fold, planes: Mapping[str, Sequence[Plane]]) -> str:
    accumulator = hashlib.sha256()
    files: dict[Path, str] = {}
    for tag, records in (("fit", fold.train), ("select", fold.validation)):
        accumulator.update(tag.encode())
        for item in records:
            record = json.dumps(asdict(item), default=str, sort_keys=True)
            accumulator.update(record.encode())
            for plane in planes[item.lesion]:
                for asset in (plane.pixels, plane.mask):
                    if asset not in files:
                        files[asset] = digest(asset)
                    accumulator.update(files[asset].encode())
                geometry = (plane.view, plane.row_mm, plane.col_mm, plane.acquired.isoformat())
                accumulator.update(json.dumps(geometry).encode())
    return accumulator.hexdigest()


def run_identity(
    design: Design, encoder_hash: str, data_hash: str, seed: int, world: int, device: str
) -> str:
    encoded = json.dumps([asdict(design), encoder_hash, data_hash, seed, world, device], sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass
class Selection:
    epoch: int = 0
    updates: int = 0
    best_epoch: int = 0
    best_area: float = -1.0
    stale: int = 0

    def observe(self, area: float) -> bool:
        if not 0 <= area <= 1:
            raise ValueError("invalid validation precision-recall area")
        self.epoch += 1
        if area > self.best_area:
            self.best_area = area
            self.best_epoch = self.epoch
            self.stale = 0
            return True
        self.stale += 1
        return False


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    named = dict(model.named_parameters())
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if key not in named or named[key].requires_grad
    }


def apply_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    keys = set(trainable_state(model))
    if keys != set(state):
        raise ValueError("model state layout does not match saved adaptation")
    model.load_state_dict(dict(state), strict=False)


def save_run(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_run(path: Path, identity: str) -> dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != 1 or data.get("identity") != identity:
        raise ValueError("saved run belongs to another protocol, encoder or dataset")
    return data

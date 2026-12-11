from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import torch
import torch.distributed as collective
from torch import nn
from torch.nn.parallel import DistributedDataParallel

T = TypeVar("T")


@dataclass(frozen=True)
class ProcessGroup:
    rank: int
    size: int
    device: torch.device

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def gather(self, item: T) -> list[T]:
        if self.size == 1:
            return [item]
        values: list[Any] = [None] * self.size
        collective.all_gather_object(values, item)
        return cast(list[T], values)

    def wrap(self, model: nn.Module) -> nn.Module:
        if self.size == 1:
            return model
        indices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=indices, broadcast_buffers=False)

    def local_batch(self, batch: int) -> int:
        if batch % self.size != 0:
            raise ValueError("global lesion batch must be divisible by process count")
        return batch // self.size

    def validation_indices(self, size: int) -> list[int]:
        return list(range(self.rank, size, self.size))


@contextmanager
def training_group(device_name: str) -> Iterator[ProcessGroup]:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if size < 1 or not 0 <= rank < size:
        raise ValueError("inconsistent distributed rank and size")
    device = torch.device(device_name)
    if device.type == "cuda":
        local = int(os.environ.get("LOCAL_RANK", str(device.index or 0)))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    if size == 1:
        yield ProcessGroup(rank, size, device)
        return
    backend = "nccl" if device.type == "cuda" else "gloo"
    collective.init_process_group(backend=backend)
    try:
        yield ProcessGroup(rank, size, device)
    finally:
        collective.destroy_process_group()

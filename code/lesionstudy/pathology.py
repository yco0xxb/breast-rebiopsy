from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import STRATA, VIEW_KINDS, digest
from .examination import ExamBatch


@dataclass(frozen=True)
class TaskShape:
    features: int
    width: int
    experts: int = 8
    rank: int = 8
    routes: int = 2
    histology: bool = True
    clinical: bool = True
    ordinal: bool = True
    adaptation: str = "experts"

    def __post_init__(self) -> None:
        if min(self.features, self.width, self.rank) < 1:
            raise ValueError("invalid feature dimension")
        if not 1 <= self.routes <= self.experts:
            raise ValueError("invalid routing budget")
        if self.adaptation not in {"experts", "full", "low_rank"}:
            raise ValueError("unknown adaptation strategy")


def encoder_from_file(path: Path, sha256: str, reported_scale: bool) -> nn.Module:
    if digest(path) != sha256:
        raise ValueError("encoder digest mismatch")
    loader = cast(Callable[..., nn.Module], torch.jit.load)
    encoder = loader(str(path), map_location="cpu")
    size = sum(parameter.numel() for parameter in encoder.parameters())
    if reported_scale and round(size / 1_000_000, 1) != 88.1:
        raise ValueError("encoder size does not match reported 88.1M")
    return encoder


class ViewPooling(nn.Module):
    def __init__(self, features: int, width: int) -> None:
        super().__init__()
        self.map = nn.Linear(features, width)
        self.kind = nn.Embedding(len(VIEW_KINDS), width)
        self.attention = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1, bias=False))

    def forward(self, features: Tensor, kinds: Tensor, owner: Tensor, count: int) -> Tensor:
        bins = len(VIEW_KINDS)
        slots = owner * bins + kinds
        projected = self.map(features) + self.kind(kinds)
        summed = projected.new_zeros(count * bins, projected.shape[-1]).index_add(0, slots, projected)
        sizes = torch.bincount(slots, minlength=count * bins).reshape(count, bins)
        means = summed.reshape(count, bins, -1) / sizes.clamp_min(1).unsqueeze(-1)
        logits = self.attention(means).squeeze(-1).masked_fill(sizes == 0, -torch.inf)
        return cast(Tensor, (means * logits.softmax(-1).unsqueeze(-1)).sum(1))


class SpecialistBank(nn.Module):
    def __init__(self, shape: TaskShape) -> None:
        super().__init__()
        self.routes = shape.routes
        self.router = nn.Linear(shape.width, shape.experts) if shape.experts > 1 else None
        self.reduce = nn.Parameter(torch.empty(shape.experts, shape.rank, shape.width))
        self.expand = nn.Parameter(torch.empty(shape.experts, shape.width, shape.rank))
        for layer in self.reduce:
            nn.init.xavier_uniform_(layer)
        for layer in self.expand:
            nn.init.normal_(layer, std=0.001)
        self.norm = nn.LayerNorm(shape.width)

    def route(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.router is None:
            index = torch.zeros((x.size(0), 1), device=x.device, dtype=torch.long)
            return index, x.new_ones(x.size(0), 1)
        values, ids = self.router(x).topk(self.routes, dim=-1)
        return ids, values.softmax(-1)

    def forward(self, x: Tensor) -> Tensor:
        source = self.norm(x)
        ids, weights = self.route(source)
        hidden = torch.einsum("bkrw,bw->bkr", self.reduce[ids], source)
        mapped = torch.einsum("bkwr,bkr->bkw", self.expand[ids], F.gelu(hidden))
        return x + torch.sum(weights.unsqueeze(-1) * mapped, dim=1)


class LowRankUpdate(nn.Module):
    def __init__(self, width: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, state: Tensor) -> Tensor:
        return cast(Tensor, state + self.up(self.down(state)))


class PathologyHead(nn.Module):
    def __init__(self, width: int, ordinal: bool) -> None:
        super().__init__()
        self.ordinal = ordinal
        self.decisions = nn.Linear(width, 2 if ordinal else 1)

    def forward(self, x: Tensor) -> Tensor:
        logits = self.decisions(x)
        first = logits[:, 0]
        benign = F.logsigmoid(-first)
        upgrade = F.logsigmoid(first)
        if not self.ordinal:
            return torch.stack((benign, upgrade), 1)
        invasive = logits[:, 1]
        return torch.stack((benign, upgrade + F.logsigmoid(-invasive), upgrade + F.logsigmoid(invasive)), 1)


def pathology_loss(log_mass: Tensor, level: Tensor) -> Tensor:
    if log_mass.ndim != 2 or log_mass.shape[1] not in {2, 3}:
        raise ValueError("pathology head must supply two or three log probabilities")
    if level.dtype != torch.long or level.shape != log_mass.shape[:1]:
        raise ValueError("invalid pathology target shape or type")
    if torch.any((level < 0) | (level > 2)):
        raise ValueError("unknown pathology level")
    target = level.clamp_max(1) if log_mass.shape[1] == 2 else level
    return F.nll_loss(log_mass, target)


def upgrade_score(log_mass: Tensor) -> Tensor:
    return log_mass[:, 1:].logsumexp(dim=-1).exp()


class LesionNetwork(nn.Module):
    def __init__(self, encoder: nn.Module, shape: TaskShape) -> None:
        super().__init__()
        self.encoder = encoder
        self.shape = shape
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(shape.adaptation == "full")
        self.encoder.train(shape.adaptation == "full")
        self.pool = ViewPooling(shape.features, shape.width)
        self.token = nn.Embedding(len(STRATA), shape.width) if shape.histology else None
        self.covariates = nn.Linear(3, shape.width) if shape.clinical else None
        inputs = 1 + int(shape.histology) + int(shape.clinical)
        self.fusion = nn.Sequential(
            nn.LayerNorm(inputs * shape.width),
            nn.Linear(inputs * shape.width, shape.width),
            nn.GELU(),
            nn.LayerNorm(shape.width),
        )
        self.bank: nn.Module | None
        if shape.adaptation == "experts":
            self.bank = SpecialistBank(shape)
        elif shape.adaptation == "low_rank":
            self.bank = LowRankUpdate(shape.width, shape.rank)
        else:
            self.bank = None
        self.head = PathologyHead(shape.width, shape.ordinal)

    def train(self, mode: bool = True) -> LesionNetwork:
        super().train(mode)
        if self.shape.adaptation != "full":
            self.encoder.eval()
        return self

    def forward(self, batch: ExamBatch) -> Tensor:
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.shape.adaptation == "full"):
            features = self.encoder(batch.pixels)
        if not isinstance(features, Tensor) or features.shape != (batch.kind.numel(), self.shape.features):
            raise ValueError("encoder must emit one feature vector for each input plane")
        image = self.pool(features, batch.kind, batch.owner, len(batch.lesions))
        inputs = [image]
        if self.token is not None:
            inputs.append(self.token(batch.stratum))
        if self.covariates is not None:
            inputs.append(self.covariates(batch.clinical))
        fused = self.fusion(torch.cat(inputs, dim=1))
        adapted = self.bank(fused) if self.bank is not None else fused
        return cast(Tensor, self.head(adapted))


def parameter_inventory(model: nn.Module) -> dict[str, int]:
    tuned = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": tuned, "frozen": total - tuned, "total": total}

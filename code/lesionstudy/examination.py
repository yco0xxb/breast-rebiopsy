from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from .acquisition import AcquisitionRanges, draw, perturb
from .cohort import ClinicalScale, Lesion
from .contracts import MAMMOGRAMS, STRATA, VIEW_KINDS, between, choice, confined, day, key, rows, unique


@dataclass(frozen=True)
class Plane:
    lesion: str
    view: str
    pixels: Path
    mask: Path
    row_mm: float
    col_mm: float
    acquired: date


@dataclass(frozen=True)
class Canvas:
    spacing: float
    height: int
    width: int
    max_resampled_pixels: int = 32000000

    def __post_init__(self) -> None:
        if not 0 < self.spacing or not math.isfinite(self.spacing):
            raise ValueError("target spacing must be finite and positive")
        if min(self.height, self.width, self.max_resampled_pixels) < 1:
            raise ValueError("invalid canvas size")


def read_planes(root: Path) -> dict[str, tuple[Plane, ...]]:
    fields = ("lesion", "view", "pixels", "mask", "row_mm", "col_mm", "acquired")
    grouped: dict[str, list[Plane]] = defaultdict(list)
    for row in rows(root / "exams.csv", fields):
        lesion = key(row["lesion"], "lesion")
        plane = Plane(
            lesion,
            choice(row["view"], VIEW_KINDS, "view"),
            confined(root, row["pixels"]),
            confined(root, row["mask"]),
            between(row["row_mm"], "row_mm", 0.0001, 100),
            between(row["col_mm"], "col_mm", 0.0001, 100),
            day(row["acquired"], "acquired"),
        )
        if plane.pixels == plane.mask:
            raise ValueError("pixels and mask use the same file")
        grouped[lesion].append(plane)
    for planes in grouped.values():
        unique((item.pixels for item in planes), "image plane within lesion")
    return {lesion: tuple(planes) for lesion, planes in grouped.items()}


def select_exam(lesion: Lesion, available: Sequence[Plane]) -> tuple[Plane, ...]:
    if any(p.acquired > lesion.biopsy or p.lesion != lesion.lesion for p in available):
        raise ValueError("post-biopsy or mismatched index imaging")
    counts = Counter(p.view for p in available)
    if any(counts[view] != 1 for view in MAMMOGRAMS):
        raise ValueError("each index examination requires bilateral CC and MLO views")
    required = {"ultrasound": "US", "mri": "MR"}.get(lesion.guidance)
    if required and not counts[required]:
        raise ValueError("missing targeted series for guidance modality")
    return tuple(
        sorted(
            (plane for plane in available if plane.view in MAMMOGRAMS or plane.view == required),
            key=lambda plane: VIEW_KINDS.index(plane.view),
        )
    )


def load_plane(path: Path) -> Tensor:
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or not arr.size:
        raise ValueError("expected a nonempty two-dimensional NPY plane")
    if arr.dtype.kind not in "buif" or not np.isfinite(arr).all():
        raise ValueError("image contains invalid values")
    return torch.tensor(arr.astype(np.float32, copy=False))


def crop_to_mask(image: Tensor, mask: Tensor) -> Tensor:
    positions = torch.nonzero(mask, as_tuple=False)
    if positions.numel() == 0:
        raise ValueError("empty breast mask after resampling")
    lo = positions.amin(dim=0)
    hi = positions.amax(dim=0) + 1
    masked = image.masked_fill(~mask, 0)
    return masked[lo[0] : hi[0], lo[1] : hi[1]]


def fit_canvas(image: Tensor, canvas: Canvas) -> Tensor:
    height, width = image.shape
    factor = min(1.0, canvas.height / height, canvas.width / width)
    h = max(1, round(height * factor))
    w = max(1, round(width * factor))
    patch = image[None, None]
    if (h, w) != (height, width):
        patch = F.interpolate(patch, size=(h, w), mode="area")
    top = (canvas.height - h) // 2
    left = (canvas.width - w) // 2
    return F.pad(patch[0], (left, canvas.width - w - left, top, canvas.height - h - top))


def prepare_plane(plane: Plane, canvas: Canvas) -> Tensor:
    pixels = load_plane(plane.pixels)
    mask = load_plane(plane.mask)
    if pixels.shape != mask.shape:
        raise ValueError("image and mask dimensions differ")
    if not torch.logical_or(mask == 0, mask == 1).all() or not mask.any():
        raise ValueError("mask must contain a binary foreground")
    height = max(1, round(pixels.shape[0] * plane.row_mm / canvas.spacing))
    width = max(1, round(pixels.shape[1] * plane.col_mm / canvas.spacing))
    if height * width > canvas.max_resampled_pixels:
        raise ValueError("resampling exceeds configured pixel budget")
    foreground = pixels[mask.bool()]
    low, high = torch.quantile(foreground, pixels.new_tensor([0.01, 0.99])).unbind()
    normal = ((pixels - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)
    target = (height, width)
    resized = F.interpolate(
        normal[None, None], size=target, mode="bilinear", align_corners=False, antialias=True
    )
    region = F.interpolate(mask[None, None], size=target, mode="nearest-exact")
    return fit_canvas(crop_to_mask(resized[0, 0], region[0, 0].bool()), canvas)


@dataclass(frozen=True)
class Observation:
    pixels: Tensor
    kind: Tensor
    clinical: Tensor
    stratum: int
    target: int
    lesion: str
    site: str


class Examinations(Dataset[Observation]):
    def __init__(
        self,
        records: Sequence[Lesion],
        planes: dict[str, tuple[Plane, ...]],
        canvas: Canvas,
        scale: ClinicalScale,
        adaptation: AcquisitionRanges | None = None,
    ) -> None:
        if not records:
            raise ValueError("no lesions for examination dataset")
        self.records = tuple(records)
        self.exams = tuple(select_exam(item, planes.get(item.lesion, ())) for item in records)
        self.canvas = canvas
        self.scale = scale
        self.adaptation = adaptation
        if adaptation is not None and any(item.partition != "development" for item in records):
            raise ValueError("acquisition randomisation restricted to development")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Observation:
        lesion = self.records[index]
        exam = self.exams[index]
        exposure = draw(self.adaptation) if self.adaptation and self.adaptation.strength else None
        images = [prepare_plane(plane, self.canvas) for plane in exam]
        if exposure:
            images = [perturb(image, exposure) for image in images]
        return Observation(
            torch.stack(images),
            torch.tensor([VIEW_KINDS.index(p.view) for p in exam]),
            torch.tensor(self.scale.transform(lesion), dtype=torch.float32),
            STRATA.index(lesion.histology),
            lesion.target,
            lesion.lesion,
            lesion.site,
        )


@dataclass(frozen=True)
class ExamBatch:
    pixels: Tensor
    kind: Tensor
    owner: Tensor
    clinical: Tensor
    stratum: Tensor
    target: Tensor
    lesions: tuple[str, ...]
    sites: tuple[str, ...]

    def to(self, device: torch.device) -> ExamBatch:
        return ExamBatch(
            self.pixels.to(device),
            self.kind.to(device),
            self.owner.to(device),
            self.clinical.to(device),
            self.stratum.to(device),
            self.target.to(device),
            self.lesions,
            self.sites,
        )


def collate(items: Sequence[Observation]) -> ExamBatch:
    if not items:
        raise ValueError("empty lesion batch")
    counts = torch.tensor([item.kind.numel() for item in items])
    return ExamBatch(
        torch.cat([item.pixels for item in items]),
        torch.cat([item.kind for item in items]),
        torch.repeat_interleave(torch.arange(len(items)), counts),
        torch.stack([item.clinical for item in items]),
        torch.tensor([item.stratum for item in items]),
        torch.tensor([item.target for item in items]),
        tuple(item.lesion for item in items),
        tuple(item.site for item in items),
    )

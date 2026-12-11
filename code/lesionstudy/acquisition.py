from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class AcquisitionRanges:
    strength: float = 1.0
    gain: float = 0.18
    angle: float = 7.0
    noise_low: float = 0.01
    noise_high: float = 0.04
    resolution: float = 1.4
    compression: float = 0.06
    contrast: float = 0.12
    window_shift: float = 0.04
    geometry: float = 0.04
    flip_probability: float = 0.5

    def __post_init__(self) -> None:
        values = tuple(vars(self).values())
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("invalid acquisition range")
        if self.noise_high < self.noise_low or self.resolution < 1:
            raise ValueError("invalid noise or archive resolution bounds")
        if self.flip_probability > 1 or self.strength * self.flip_probability > 1:
            raise ValueError("invalid scaled reflection probability")
        if self.strength * max(self.contrast, self.compression, self.gain) >= 1:
            raise ValueError("scaled acquisition transform would collapse image")


@dataclass(frozen=True)
class Exposure:
    gain: float
    compression: float
    radians: float
    reflect: bool
    contrast: float
    window_shift: float
    shear: float
    translate_x: float
    translate_y: float
    noise: float
    downsample: float

    def affine(self, reference: Tensor) -> Tensor:
        cosine = math.cos(self.radians)
        sine = math.sin(self.radians)
        direction = -1.0 if self.reflect else 1.0
        return reference.new_tensor(
            [
                [direction * cosine, -sine + self.shear, self.translate_x],
                [direction * sine, cosine / self.compression, self.translate_y],
            ]
        )[None]


def draw(ranges: AcquisitionRanges, generator: torch.Generator | None = None) -> Exposure:
    r: list[float] = torch.rand(11, generator=generator).tolist()
    strength = ranges.strength

    def symmetric(index: int, radius: float) -> float:
        return (2.0 * r[index] - 1.0) * strength * radius

    level = int(3 * r[1]) - 1
    return Exposure(
        1.0 + symmetric(0, ranges.gain),
        1.0 + level * strength * ranges.compression,
        math.radians(symmetric(2, ranges.angle)),
        r[3] < strength * ranges.flip_probability,
        1.0 + symmetric(4, ranges.contrast),
        symmetric(5, ranges.window_shift),
        symmetric(6, ranges.geometry),
        symmetric(7, ranges.geometry),
        symmetric(8, ranges.geometry),
        strength * (ranges.noise_low + r[9] * (ranges.noise_high - ranges.noise_low)),
        1.0 + r[10] * strength * (ranges.resolution - 1.0),
    )


def rescale_archive(image: Tensor, factor: float) -> Tensor:
    if factor == 1.0:
        return image
    height, width = image.shape[-2:]
    reduced = max(1, round(height / factor)), max(1, round(width / factor))
    coarse = F.interpolate(image, size=reduced, mode="area")
    return F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)


def perturb(image: Tensor, settings: Exposure, generator: torch.Generator | None = None) -> Tensor:
    if image.ndim != 3 or image.shape[0] != 1:
        raise ValueError("expected one image plane")
    signal = image.unsqueeze(0) * settings.gain
    grid = F.affine_grid(settings.affine(image), list(signal.size()), align_corners=False)
    warped = F.grid_sample(signal, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    adjusted = (warped - 0.5) * settings.contrast + 0.5 + settings.window_shift
    if settings.noise:
        noise = torch.randn(adjusted.shape, dtype=adjusted.dtype, generator=generator)
        adjusted = adjusted + noise.to(adjusted.device) * settings.noise
    return rescale_archive(adjusted, settings.downsample).squeeze(0).clamp(0.0, 1.0)

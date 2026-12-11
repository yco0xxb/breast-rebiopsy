from __future__ import annotations

import csv
import math
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .contracts import VIEW_KINDS, between, choice, confined, day, digest, integer, key, rows, unique


@dataclass(frozen=True)
class ArchivePlane:
    lesion: str
    view: str
    source: Path
    mask: Path
    frame: int
    acquired: str
    row_mm: float | None
    col_mm: float | None

    @classmethod
    def read(cls, catalogue: Path) -> tuple[ArchivePlane, ...]:
        fields = ("lesion", "view", "source", "mask", "frame", "acquired", "row_mm", "col_mm")
        entries = []
        for row in rows(catalogue, fields):
            if bool(row["row_mm"]) != bool(row["col_mm"]):
                raise ValueError("manual spacing requires a complete pair")
            entries.append(
                cls(
                    key(row["lesion"], "lesion"),
                    choice(row["view"], VIEW_KINDS, "view"),
                    confined(catalogue.parent, row["source"]),
                    confined(catalogue.parent, row["mask"]),
                    integer(row["frame"], "zero-based frame"),
                    day(row["acquired"], "acquired").isoformat(),
                    between(row["row_mm"], "row_mm", 0.0001, 100) if row["row_mm"] else None,
                    between(row["col_mm"], "col_mm", 0.0001, 100) if row["col_mm"] else None,
                )
            )
        unique(((p.lesion, p.source, p.frame) for p in entries), "catalogued frame")
        return tuple(entries)


def spacing_pair(value: Any) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError("pixel spacing must have two elements")
    row, col = (float(x) for x in value)
    if not all(math.isfinite(x) and x > 0 for x in (row, col)):
        raise ValueError("invalid physical pixel spacing")
    return row, col


def frame_groups(data: Any, frame: int) -> list[Any]:
    result = []
    per_frame = getattr(data, "PerFrameFunctionalGroupsSequence", ())
    if per_frame:
        if frame >= len(per_frame):
            raise ValueError("missing per-frame geometry")
        result.append(per_frame[frame])
    shared = getattr(data, "SharedFunctionalGroupsSequence", ())
    if shared:
        result.append(shared[0])
    return result


def geometry(data: Any, entry: ArchivePlane) -> tuple[float, float, str]:
    if entry.row_mm is not None and entry.col_mm is not None:
        return entry.row_mm, entry.col_mm, "catalogued"
    for item in frame_groups(data, entry.frame):
        measures = getattr(item, "PixelMeasuresSequence", ())
        if measures and hasattr(measures[0], "PixelSpacing"):
            row, col = spacing_pair(measures[0].PixelSpacing)
            return row, col, "frame_measures"
    if hasattr(data, "PixelSpacing"):
        row, col = spacing_pair(data.PixelSpacing)
        return row, col, "pixel_spacing"
    if entry.view == "US":
        regions = getattr(data, "SequenceOfUltrasoundRegions", ())
        physical = set()
        for region in regions:
            x_unit = getattr(region, "PhysicalUnitsXDirection", None)
            y_unit = getattr(region, "PhysicalUnitsYDirection", None)
            if (x_unit, y_unit) != (3, 3):
                continue
            physical.add(spacing_pair((10 * abs(region.PhysicalDeltaY), 10 * abs(region.PhysicalDeltaX))))
        if len(physical) == 1:
            row, col = next(iter(physical))
            return row, col, "ultrasound_region_cm"
    raise ValueError("patient-plane spacing unavailable; supply adjudicated spacing in catalogue")


def linear_rescale(data: Any, frame: int) -> tuple[float, float]:
    if getattr(data, "ModalityLUTSequence", None):
        raise ValueError("nonlinear modality LUT requires prior modality-specific conversion")
    target = data
    for group in frame_groups(data, frame):
        transformation = getattr(group, "PixelValueTransformationSequence", ())
        if transformation:
            target = transformation[0]
            break
    gain = float(getattr(target, "RescaleSlope", 1.0))
    intercept = float(getattr(target, "RescaleIntercept", 0.0))
    if not math.isfinite(gain) or not math.isfinite(intercept) or gain == 0:
        raise ValueError("nonfinite or singular modality transform")
    return gain, intercept


def tissue_mask(path: Path, shape: tuple[int, ...], frame: int) -> NDArray[np.bool_]:
    masks = np.load(path, allow_pickle=False)
    if not isinstance(masks, np.ndarray):
        raise ValueError("mask must be an NPY plane or stack")
    if masks.ndim == 3:
        if frame >= masks.shape[0]:
            raise ValueError("mask lacks selected frame")
        masks = masks[frame]
    if masks.shape != shape:
        raise ValueError("mask and decoded frame have different geometry")
    if not np.all(np.isin(masks, [0, 1])) or not np.any(masks):
        raise ValueError("foreground mask must be binary and nonempty")
    return np.asarray(masks, dtype=np.bool_)


def decode(entry: ArchivePlane) -> tuple[NDArray[np.float32], NDArray[np.bool_], float, float, str]:
    import pydicom
    from pydicom.pixels import pixel_array

    data = pydicom.dcmread(entry.source, stop_before_pixels=True)
    if getattr(data, "BurnedInAnnotation", None) != "NO":
        raise ValueError("conversion requires input reviewed for burned-in annotations")
    if data.PhotometricInterpretation not in {"MONOCHROME1", "MONOCHROME2"} or int(data.SamplesPerPixel) != 1:
        raise ValueError("expected a scalar grayscale acquisition")
    frames = int(getattr(data, "NumberOfFrames", 1))
    if not 0 <= entry.frame < frames:
        raise ValueError("selected frame outside acquisition")
    row, col, origin = geometry(data, entry)
    raw = np.asarray(pixel_array(entry.source, index=entry.frame))
    if raw.ndim != 2 or raw.shape != (data.Rows, data.Columns):
        raise ValueError("decoded image has unexpected geometry")
    mask = tissue_mask(entry.mask, raw.shape, entry.frame)
    if hasattr(data, "PixelPaddingValue"):
        padding = int(data.PixelPaddingValue)
        limit = int(getattr(data, "PixelPaddingRangeLimit", padding))
        mask &= (raw < min(padding, limit)) | (raw > max(padding, limit))
        if not np.any(mask):
            raise ValueError("all foreground pixels are padding")
    gain, offset = linear_rescale(data, entry.frame)
    pixels = raw.astype(np.float32) * gain + offset
    if not np.isfinite(pixels).all():
        raise ValueError("nonfinite converted pixels")
    if data.PhotometricInterpretation == "MONOCHROME1":
        extrema = pixels[mask]
        pixels = float(extrema.min()) + float(extrema.max()) - pixels
    pixels[~mask] = 0
    return pixels, mask, row, col, origin


def convert_archive(catalogue: Path, output: Path) -> dict[str, object]:
    entries = ArchivePlane.read(catalogue)
    if output.exists():
        raise FileExistsError("select a new destination for the converted archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    sources: Counter[str] = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        stage = Path(staging) / "converted"
        stage.mkdir()
        assets = stage / "planes"
        assets.mkdir()
        with (stage / "exams.csv").open("w", newline="") as manifest:
            writer = csv.writer(manifest)
            writer.writerow(("lesion", "view", "pixels", "mask", "row_mm", "col_mm", "acquired"))
            for i, entry in enumerate(entries):
                pixels, mask, row, col, origin = decode(entry)
                sources[origin] += 1
                pixel_file = assets / f"view-{i:07d}.npy"
                mask_file = assets / f"region-{i:07d}.npy"
                np.save(pixel_file, pixels, allow_pickle=False)
                np.save(mask_file, mask, allow_pickle=False)
                writer.writerow(
                    (
                        entry.lesion,
                        entry.view,
                        pixel_file.relative_to(stage).as_posix(),
                        mask_file.relative_to(stage).as_posix(),
                        row,
                        col,
                        entry.acquired,
                    )
                )
        stage.rename(output)
    return {
        "planes": len(entries),
        "lesions": len({x.lesion for x in entries}),
        "spacing_sources": dict(sources),
        "view_counts": dict(Counter(x.view for x in entries)),
        "exam_manifest_sha256": digest(output / "exams.csv"),
    }

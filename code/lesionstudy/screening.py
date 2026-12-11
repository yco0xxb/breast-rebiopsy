from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .archive import linear_rescale
from .contracts import MAMMOGRAMS, confined, digest, iter_rows

CSAW_FIELDS = ("anon_patientid", "exam_year", "anon_filename", "imagelaterality", "viewposition")
EMBED_CLINICAL = ("empi_anon", "acc_anon", "desc")
EMBED_IMAGE = (
    "empi_anon",
    "acc_anon",
    "anon_dicom_path",
    "ImageLateralityFinal",
    "ViewPosition",
    "FinalImageType",
)


@dataclass(frozen=True, slots=True)
class ScreeningImage:
    subject: str
    group: str
    view: str
    image_type: str
    relative: str


def image_reference(raw: str, source: str) -> str:
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or "\\" in raw or ":" in raw:
        raise ValueError("invalid release-relative image reference")
    if path.suffix.lower() != ".dcm":
        raise ValueError("expected a DICOM file in the source image index")
    if source == "CSAW-CC" and len(path.parts) != 1:
        raise ValueError("CSAW-CC anon_filename must be a filename")
    if source == "EMBED" and path.parts[0] != "images":
        raise ValueError("expected image key below the EMBED images directory")
    return path.as_posix()


@dataclass
class ScreeningCatalogue:
    source: str
    images: tuple[ScreeningImage, ...]
    exclusions: dict[str, int]
    source_digests: dict[str, str]

    @classmethod
    def csaw(cls, table: Path) -> ScreeningCatalogue:
        images = []
        names: set[str] = set()
        for row in iter_rows(table, CSAW_FIELDS, project=True):
            who, year, name, side, projection = (row[k] for k in CSAW_FIELDS)
            if not who or len(year) != 4 or not year.isascii() or not year.isdigit():
                raise ValueError("missing CSAW-CC subject or invalid exam_year")
            if side not in ("Left", "Right") or projection not in ("CC", "MLO"):
                raise ValueError("unknown CSAW-CC laterality or view")
            ref = image_reference(name, "CSAW-CC")
            if ref in names:
                raise ValueError("duplicate CSAW-CC image filename")
            names.add(ref)
            images.append(ScreeningImage(who, year, f"{side[0]}_{projection}", "2D", ref))
        return cls("CSAW-CC", tuple(images), {}, {"screening_csv": digest(table)})

    @classmethod
    def embed(cls, metadata: Path, clinical: Path) -> ScreeningCatalogue:
        screening = set()
        for row in iter_rows(clinical, EMBED_CLINICAL, project=True):
            who, accession, description = (row[k] for k in EMBED_CLINICAL)
            if not who or not accession:
                raise ValueError("missing EMBED subject or accession in clinical table")
            if "screen" in description.casefold():
                screening.add((who, accession))
        indexed: dict[str, ScreeningImage] = {}
        excluded: Counter[str] = Counter()
        for row in iter_rows(metadata, EMBED_IMAGE, project=True):
            who, accession, name, side, projection, acquisition = (row[k] for k in EMBED_IMAGE)
            if not who or not accession:
                raise ValueError("missing EMBED subject or accession in metadata")
            if (who, accession) not in screening:
                excluded["outside_screening_exam_set"] += 1
                continue
            image_type = {"2d": "2D", "cview": "C-view"}.get(acquisition.lower().replace("-", ""))
            if image_type is None:
                excluded["other_image_type"] += 1
                continue
            view = f"{side.upper()}_{projection.upper()}"
            if view not in MAMMOGRAMS:
                excluded["nonstandard_or_unknown_view"] += 1
                continue
            ref = image_reference(name, "EMBED")
            item = ScreeningImage(who, accession, view, image_type, ref)
            if ref in indexed:
                if indexed[ref] != item:
                    raise ValueError("conflicting metadata for one EMBED DICOM")
                excluded["repeated_image_row"] += 1
                continue
            indexed[ref] = item
        return cls(
            "EMBED",
            tuple(indexed.values()),
            dict(excluded),
            {"metadata_csv": digest(metadata), "clinical_csv": digest(clinical)},
        )

    def summary(self) -> dict[str, Any]:
        groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for entry in self.images:
            groups[(entry.subject, entry.group)][entry.view] += 1
        report = {
            "source": self.source,
            "role": "foundation_pretraining",
            "images": len(self.images),
            "subjects": len({x.subject for x in self.images}),
            "view_counts": dict(Counter(x.view for x in self.images)),
            "image_types": dict(Counter(x.image_type for x in self.images)),
            "excluded_metadata_rows": self.exclusions,
            "file_sha256": self.source_digests,
        }
        if self.source == "CSAW-CC":
            report["subject_years"] = len(groups)
            report["subject_years_with_repeated_view"] = sum(max(v.values()) > 1 for v in groups.values())
        else:
            report["screening_exams_with_selected_images"] = len(groups)
        return report


class ScreeningPixels(Dataset[Tensor]):
    def __init__(self, catalogue: ScreeningCatalogue, image_root: Path) -> None:
        self.catalogue = catalogue
        self.root = image_root
        if not self.root.is_dir():
            raise ValueError("local screening image directory is missing")
        self.by_name: dict[str, str] = {}
        if catalogue.source == "CSAW-CC":
            wanted = {r.relative for r in catalogue.images}
            for path in self.root.rglob("*"):
                if path.name in wanted and path.is_file():
                    if path.name in self.by_name:
                        raise ValueError("ambiguous local CSAW-CC filename")
                    self.by_name[path.name] = path.relative_to(self.root).as_posix()

    def __len__(self) -> int:
        return len(self.catalogue.images)

    def __getitem__(self, index: int) -> Tensor:
        from pydicom import dcmread

        entry = self.catalogue.images[index]
        relative = self.by_name.get(entry.relative, entry.relative)
        path = confined(self.root, relative)
        ds = dcmread(path)
        if int(getattr(ds, "NumberOfFrames", 1)) != 1 or ds.SamplesPerPixel != 1:
            raise ValueError("expected a single grayscale mammogram")
        polarity = ds.PhotometricInterpretation
        if polarity not in ("MONOCHROME1", "MONOCHROME2"):
            raise ValueError("unsupported screening image photometry")
        raw = ds.pixel_array
        if raw.shape != (ds.Rows, ds.Columns):
            raise ValueError("pixel matrix differs from DICOM header")
        mask = np.ones(raw.shape, dtype=bool)
        if hasattr(ds, "PixelPaddingValue"):
            p = int(ds.PixelPaddingValue)
            q = int(getattr(ds, "PixelPaddingRangeLimit", p))
            mask = (raw < min(p, q)) | (raw > max(p, q))
        if not mask.any():
            raise ValueError("empty screening image after removing DICOM padding")
        gain, offset = linear_rescale(ds, 0)
        pixels = raw.astype(np.float32) * gain + offset
        usable = pixels[mask]
        if not np.isfinite(usable).all():
            raise ValueError("nonfinite screening image")
        lo, hi = float(usable.min()), float(usable.max())
        if hi > lo:
            pixels = (pixels - lo) / (hi - lo)
            if polarity == "MONOCHROME1":
                pixels = 1.0 - pixels
        else:
            pixels.fill(0)
        pixels[~mask] = 0
        return torch.from_numpy(pixels).unsqueeze(0)


def screening_report(catalogue: ScreeningCatalogue, image_root: Path | None, count: int) -> dict[str, Any]:
    report = catalogue.summary()
    if count < 0 or count > len(catalogue.images):
        raise ValueError("requested pixel reads outside the selected catalogue")
    if count:
        if image_root is None:
            raise ValueError("pixel reads require a local image directory")
        dataset = ScreeningPixels(catalogue, image_root)
        shapes: Counter[str] = Counter()
        for i in range(count):
            _, height, width = dataset[i].shape
            shapes[f"{height}x{width}"] += 1
        report["pixel_check"] = {"decoded": count, "shapes": dict(shapes)}
    else:
        report["pixel_check"] = {"decoded": 0}
    return report

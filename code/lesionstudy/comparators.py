from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import Tensor, nn
from torchvision.models import resnet50, vit_b_16

from .cohort import Fold, Lesion
from .contracts import between, choice, digest, key, rows, unique
from .discrimination import Ranking, Scores
from .examination import ExamBatch
from .pathology import PathologyHead, TaskShape

CATEGORIES = ("3", "4A", "4B", "4C", "5")
DESCRIPTORS = ("shape", "margin", "calcification", "distribution")


@dataclass(frozen=True)
class Description:
    lesion: str
    category: str
    sampled_mm: float | None
    palpable: bool | None
    morphology: tuple[str, ...]

    @classmethod
    def read(cls, path: Path) -> dict[str, Description]:
        records = rows(path, ("lesion", "category", "sampled_mm", "palpable", *DESCRIPTORS))
        unique((row["lesion"] for row in records), "descriptor lesion")
        result = {}
        for row in records:
            name = key(row["lesion"], "descriptor lesion")
            category = choice(row["category"], CATEGORIES, "reporting category")
            tissue = between(row["sampled_mm"], "sampled_mm", 0, 1000) if row["sampled_mm"] else None
            palpable = choice(row["palpable"], ("0", "1", ""), "palpable")
            morphology = tuple(key(row[field], field) if row[field] else "missing" for field in DESCRIPTORS)
            result[name] = cls(
                name, category, tissue, None if palpable == "" else palpable == "1", morphology
            )
        return result


def design_matrix(
    records: tuple[Lesion, ...], descriptions: dict[str, Description], arm: str
) -> tuple[np.ndarray, list[int], list[int]]:
    values: list[list[object]] = []
    numeric = [0, 1, 2]
    categorical = [3, 4]
    if arm == "descriptors":
        numeric.extend([5, 6])
        categorical.extend(range(7, 7 + len(DESCRIPTORS)))
    for lesion in records:
        if lesion.lesion not in descriptions:
            raise ValueError("missing descriptor for study lesion")
        entry = descriptions[lesion.lesion]
        row: list[object] = [
            lesion.age,
            lesion.size_mm,
            "ABCD".index(lesion.density),
            lesion.histology,
            entry.category,
        ]
        if arm == "descriptors":
            row.extend(
                [
                    np.nan if entry.sampled_mm is None else entry.sampled_mm,
                    np.nan if entry.palpable is None else float(entry.palpable),
                ]
            )
            row.extend(entry.morphology)
        values.append(row)
    return np.asarray(values, dtype=object), numeric, categorical


class TabularResult(TypedDict):
    held_hospitals: list[str]
    auroc: float
    auprc: float
    lesions: list[str]
    risks: list[float]


def tabular_fit(
    fold: Fold, descriptions: dict[str, Description], arm: str, seed: int, strength: float
) -> TabularResult:
    fold.check()
    predicted = structured_probabilities(fold.train, fold.validation, descriptions, arm, seed, strength)
    sample = Scores.pair([x.target > 0 for x in fold.validation], predicted)
    ranking = Ranking.from_scores(sample)
    return {
        "held_hospitals": sorted({item.site for item in fold.validation}),
        "auroc": ranking.roc_area,
        "auprc": ranking.average_precision,
        "lesions": [x.lesion for x in fold.validation],
        "risks": sample.p.tolist(),
    }


def structured_probabilities(
    training: tuple[Lesion, ...],
    held: tuple[Lesion, ...],
    descriptions: dict[str, Description],
    arm: str,
    seed: int,
    strength: float,
) -> list[float]:
    if not training or not held or any(item.partition != "development" for item in training):
        raise ValueError("structured models require a development training population")
    if {item.subject for item in training} & {item.subject for item in held}:
        raise ValueError("structured model has overlapping subjects")
    choice(arm, ("clinical", "descriptors", "category"), "structured comparator")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("model complexity parameter must be positive")
    y = np.array([row.target > 0 for row in training], dtype=int)
    if np.unique(y).size < 2:
        raise ValueError("training fold requires cases and controls")
    if arm == "category":
        counts = {k: [0, 0] for k in CATEGORIES}
        for lesion in training:
            entry = descriptions[lesion.lesion]
            counts[entry.category][0] += int(lesion.target > 0)
            counts[entry.category][1] += 1
        from sklearn.isotonic import IsotonicRegression

        observed = [i for i, name in enumerate(CATEGORIES) if counts[name][1]]
        categories = [counts[CATEGORIES[i]] for i in observed]
        estimator = IsotonicRegression(out_of_bounds="clip")
        estimator.fit(observed, [a / b for a, b in categories], sample_weight=[b for _, b in categories])
        predicted = estimator.predict([CATEGORIES.index(descriptions[x.lesion].category) for x in held])
    else:
        train, continuous, factors = design_matrix(training, descriptions, arm)
        validation, _, _ = design_matrix(held, descriptions, arm)
        scaling = Pipeline(
            [
                ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        encode = ColumnTransformer(
            [
                ("continuous", scaling, continuous),
                ("factors", OneHotEncoder(handle_unknown="ignore", sparse_output=False), factors),
            ]
        )
        classifier: Any
        if arm == "clinical":
            classifier = LogisticRegression(C=strength, max_iter=1000, random_state=seed)
        else:
            classifier = GradientBoostingClassifier(
                n_estimators=max(1, round(strength * 100)), max_depth=2, random_state=seed
            )
        pipeline = Pipeline([("encode", encode), ("estimate", classifier)])
        pipeline.fit(train, y)
        predicted = pipeline.predict_proba(validation)[:, 1]
    return [float(risk) for risk in predicted]


class ImageComparator(nn.Module):
    def __init__(self, encoder: nn.Module, width: int, train_encoder: bool, rgb: bool) -> None:
        super().__init__()
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(train_encoder)
        self.train_encoder = train_encoder
        self.rgb = rgb
        self.head = PathologyHead(width, False)

    def train(self, mode: bool = True) -> ImageComparator:
        super().train(mode)
        if not self.train_encoder:
            self.encoder.eval()
        return self

    def forward(self, batch: ExamBatch) -> Tensor:
        pixels = batch.pixels.expand(-1, 3, -1, -1) if self.rgb else batch.pixels
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.train_encoder):
            features = self.encoder(pixels)
        if features.ndim != 2 or features.size(0) != pixels.size(0):
            raise ValueError("comparator encoder must produce per-plane feature vectors")
        means = features.new_zeros((len(batch.lesions), features.size(1))).index_add(0, batch.owner, features)
        counts = torch.bincount(batch.owner, minlength=len(batch.lesions))
        return cast(Tensor, self.head(means / counts.unsqueeze(-1)))


def comparison_image_model(
    name: str,
    encoder: nn.Module | None,
    shape: TaskShape,
    weights: Path,
    checksum: str,
    height: int,
    width: int,
) -> nn.Module:
    if name == "linear_probe":
        if encoder is None:
            raise ValueError("linear probe requires a supplied foundation encoder")
        return ImageComparator(encoder, shape.features, False, False)
    if name == "resnet50":
        conv = resnet50(weights=None)
        dimension = conv.fc.in_features
        conv.fc = nn.Identity()
        return ImageComparator(conv, dimension, True, True)
    if name != "imagenet_vit":
        raise ValueError("unknown image comparator")
    if width != height or width % 16:
        raise ValueError("ViT-B/16 requires a square canvas divisible by 16")
    if digest(weights) != checksum:
        raise ValueError("ImageNet initialisation digest mismatch")
    transformer = vit_b_16(weights=None, image_size=width)
    transformer.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    transformer.heads = nn.Identity()
    return ImageComparator(transformer, transformer.hidden_dim, True, True)

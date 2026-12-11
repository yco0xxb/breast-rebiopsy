from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from .contracts import OPERATING_POINT, between, boolean, choice, day, key, ratio, rows, unique
from .discrimination import Ranking, Scores
from .uncertainty import percentile


@dataclass(frozen=True)
class Reading:
    lesion: str
    reader: str
    role: str
    condition: str
    session: date
    risk: float
    repeat: bool
    upgraded: bool
    model: float

    @classmethod
    def read(cls, path: Path) -> tuple[Reading, ...]:
        fields = ("lesion", "reader", "role", "condition", "session", "risk", "repeat", "upgraded", "model")
        result = []
        for row in rows(path, fields):
            result.append(
                cls(
                    key(row["lesion"], "lesion"),
                    key(row["reader"], "reader"),
                    choice(row["role"], ("radiologist", "fellow", "surgeon"), "reader role"),
                    choice(row["condition"], ("assisted", "unaided"), "reader condition"),
                    day(row["session"], "session"),
                    between(row["risk"], "reader risk", 0, 1),
                    boolean(row["repeat"], "repeat"),
                    boolean(row["upgraded"], "outcome"),
                    between(row["model"], "model risk", 0, 1),
                )
            )
        return tuple(result)


@dataclass(frozen=True)
class PairedReading:
    unaided: Reading
    assisted: Reading


class ReaderStudy:
    def __init__(self, readings: tuple[Reading, ...]) -> None:
        unique(((r.reader, r.lesion, r.condition) for r in readings), "reader-condition-lesion")
        sessions: dict[tuple[str, str], dict[str, Reading]] = defaultdict(dict)
        roles: dict[str, set[str]] = defaultdict(set)
        targets: dict[str, set[tuple[bool, float]]] = defaultdict(set)
        readers: dict[str, set[str]] = defaultdict(set)
        for reading in readings:
            sessions[(reading.reader, reading.lesion)][reading.condition] = reading
            roles[reading.reader].add(reading.role)
            targets[reading.lesion].add((reading.upgraded, reading.model))
            readers[reading.lesion].add(reading.reader)
        if not sessions or any(len(pair) != 2 for pair in sessions.values()):
            raise ValueError("incomplete paired reader assessments")
        if any(len(role) != 1 for role in roles.values()):
            raise ValueError("reader role changed between observations")
        if any(len(target) != 1 for target in targets.values()):
            raise ValueError("outcome or model score is inconsistent for the same lesion")
        pairs = []
        for arms in sessions.values():
            a, b = arms["unaided"], arms["assisted"]
            if abs((a.session - b.session).days) < 28:
                raise ValueError("washout interval shorter than four weeks")
            pairs.append(PairedReading(a, b))
        self.pairs = tuple(pairs)
        self.reader_roles = {r: next(iter(role)) for r, role in roles.items()}
        self.lesion_readers = readers

    def design_summary(self) -> dict[str, object]:
        lesions = {r.unaided.lesion: r.unaided.upgraded for r in self.pairs}
        first = Counter(
            "unaided" if p.unaided.session < p.assisted.session else "assisted" for p in self.pairs
        )
        return {
            "lesions": len(lesions),
            "upgrades": sum(lesions.values()),
            "prevalence": sum(lesions.values()) / len(lesions),
            "readers": len(self.reader_roles),
            "roles": dict(Counter(self.reader_roles.values())),
            "readers_per_lesion": dict(Counter(len(x) for x in self.lesion_readers.values())),
            "first_reading": dict(first),
            "minimum_washout_days": min(
                abs((p.unaided.session - p.assisted.session).days) for p in self.pairs
            ),
        }

    def overrides(self) -> dict[str, int | float | None]:
        high = [p.assisted for p in self.pairs if p.assisted.model >= OPERATING_POINT]
        low = [p.assisted for p in self.pairs if p.assisted.model < OPERATING_POINT]
        correct_high = [r for r in high if r.upgraded]
        declined = sum(not r.repeat for r in high)
        correct_declined = sum(not r.repeat for r in correct_high)
        escalated = sum(r.repeat for r in low)
        return {
            "high_readings": len(high),
            "low_readings": len(low),
            "high_declined": declined,
            "correct_high_declined": correct_declined,
            "declined_per_high": ratio(declined, len(high)),
            "correct_declined_per_high": ratio(correct_declined, len(high)),
            "declined_per_correct_high": ratio(correct_declined, len(correct_high)),
            "low_escalated": escalated,
            "escalated_per_low": ratio(escalated, len(low)),
        }

    def agreement(self) -> dict[str, object]:
        by_lesion: dict[str, list[Reading]] = defaultdict(list)
        for pair in self.pairs:
            by_lesion[pair.unaided.lesion].append(pair.unaided)
        cross: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
        for panel in by_lesion.values():
            for a, b in combinations(sorted(panel, key=lambda r: r.reader), 2):
                cross[(a.reader, b.reader)].append((int(a.repeat), int(b.repeat)))
        estimates = []
        for paired in cross.values():
            a, b = np.asarray(paired).T
            observed = float(np.mean(a == b))
            expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
            kappa = ratio(observed - expected, 1 - expected)
            if kappa is not None:
                estimates.append((kappa, len(paired)))
        total = sum(n for _, n in estimates)
        return {
            "reader_pairs": len(cross),
            "estimable_pairs": len(estimates),
            "overlap_weighted_kappa": ratio(sum(k * n for k, n in estimates), total),
            "comparisons_contributing": total,
        }

    def differences(self, repeats: int, seed: int) -> dict[str, object]:
        if repeats < 2:
            raise ValueError("reader bootstrap needs multiple draws")
        by_lesion: dict[str, list[int]] = defaultdict(list)
        for index, pair in enumerate(self.pairs):
            by_lesion[pair.unaided.lesion].append(index)
        clusters = list(by_lesion.values())
        labels = np.array([p.unaided.upgraded for p in self.pairs])
        scores = [
            np.array([p.unaided.risk for p in self.pairs]),
            np.array([p.assisted.risk for p in self.pairs]),
            np.array([p.assisted.model for p in self.pairs]),
        ]

        def areas(indices: list[int]) -> list[float]:
            return [
                Ranking.from_scores(Scores.pair(labels[indices], column[indices])).roc_area
                for column in scores
            ]

        all_areas = areas(list(range(len(labels))))
        primary = all_areas[1] - all_areas[0]
        secondary = all_areas[1] - all_areas[2]
        rng = np.random.default_rng(seed)
        gains: list[float] = []
        gaps: list[float] = []
        for _ in range(repeats):
            selected = rng.integers(len(clusters), size=len(clusters))
            indices = [j for i in selected for j in clusters[i]]
            if len(np.unique(labels[indices])) < 2:
                continue
            a, b, c = areas(indices)
            gains.append(b - a)
            gaps.append(b - c)
        return {
            "pooled_reading_auc": dict(zip(("unaided", "assisted", "model"), all_areas, strict=True)),
            "assisted_minus_unaided": vars(percentile(primary, gains, repeats, 0.95)),
            "assisted_minus_model": vars(percentile(secondary, gaps, repeats, 0.95)),
        }

    def report(self, repeats: int, seed: int) -> dict[str, object]:
        return {
            "design": self.design_summary(),
            "accuracy": self.differences(repeats, seed),
            "unaided_agreement": self.agreement(),
            "overrides": self.overrides(),
        }

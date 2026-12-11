from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")
STRATA = (
    "atypical_ductal_hyperplasia",
    "papilloma_with_atypia",
    "discordant_benign",
    "classic_lobular_carcinoma_in_situ",
    "flat_epithelial_atypia",
    "radial_scar",
    "papilloma_without_atypia",
)
GUIDANCE = ("mammography", "tomosynthesis", "ultrasound", "mri")
MAMMOGRAMS = ("L_CC", "R_CC", "L_MLO", "R_MLO")
VIEW_KINDS = (*MAMMOGRAMS, "US", "MR")
LEVELS = ("no_upgrade", "in_situ", "invasive")
DEVELOPMENT = frozenset("ABC")
EXTERNAL = frozenset("DEF")
REGIONS = dict(zip("ABCDEF", ("I", "I", "II", "II", "III", "III"), strict=True))
ACCRUAL_START = date(2016, 1, 1)
TEMPORAL_START = date(2024, 7, 1)
WINDOW_START = date(2025, 3, 1)
WINDOW_END = date(2025, 9, 30)
BANDS = (0.05, 0.10, 0.20, 0.40)
DECISIONS = (0.10, 0.15, 0.20, 0.30)
OPERATING_POINT = 0.20


def number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{field} requires a number")
    try:
        converted = float(value)
    except ValueError as error:
        raise ValueError(f"{field} requires a number") from error
    if not math.isfinite(converted):
        raise ValueError(f"{field} must be finite")
    return converted


def between(value: object, field: str, low: float, high: float) -> float:
    parsed = number(value, field)
    if not low <= parsed <= high:
        raise ValueError(f"{field} is outside [{low}, {high}]")
    return parsed


def integer(value: object, field: str, minimum: int = 0) -> int:
    parsed = number(value, field)
    if parsed != int(parsed) or parsed < minimum:
        raise ValueError(f"{field} requires an integer >= {minimum}")
    return int(parsed)


def boolean(value: str, field: str) -> bool:
    if value == "1":
        return True
    if value == "0":
        return False
    raise ValueError(f"{field} requires 0 or 1")


def day(value: str, field: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{field} requires a calendar date") from error
    if value != parsed.isoformat():
        raise ValueError(f"{field} requires YYYY-MM-DD")
    return parsed


def choice(value: T, allowed: Iterable[T], field: str) -> T:
    if value not in allowed:
        raise ValueError(f"unrecognised {field}")
    return value


def key(value: str, field: str) -> str:
    if not value or len(value) > 70 or not value.isascii():
        raise ValueError(f"invalid {field} study key")
    if not all(c.isalnum() or c in "_-" for c in value):
        raise ValueError(f"invalid {field} study key")
    return value


def confined(root: Path, relative: str) -> Path:
    entry = Path(relative)
    if not relative or entry.is_absolute() or ".." in entry.parts:
        raise ValueError("asset reference must be relative to study directory")
    candidate = (root / entry).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError("asset reference escapes study directory")
    if not candidate.is_file():
        raise ValueError("referenced asset is missing")
    return candidate


def iter_rows(path: Path, required: Sequence[str], *, project: bool = False) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields is None or len(fields) != len(set(fields)):
            raise ValueError("missing or duplicated CSV header")
        missing = set(required).difference(fields)
        if missing:
            raise ValueError("missing CSV columns " + ", ".join(sorted(missing)))
        selected = required if project else fields
        seen = False
        for index, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"wrong number of columns at row {index}")
            seen = True
            yield {name: row[name].strip() for name in selected}
        if not seen:
            raise ValueError("empty study table")


def rows(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    return list(iter_rows(path, required))


def unique(values: Iterable[T], field: str) -> set[T]:
    seen: set[T] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {field}")
        seen.add(value)
    return seen


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, obj: object) -> None:
    data = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data.encode())
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def groups(values: Sequence[T]) -> Mapping[T, list[int]]:
    result: dict[T, list[int]] = {}
    for index, value in enumerate(values):
        result.setdefault(value, []).append(index)
    return result

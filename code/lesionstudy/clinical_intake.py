from __future__ import annotations

import csv
import os
import tempfile
from collections import Counter
from dataclasses import fields
from pathlib import Path
from typing import Any

from .cohort import Cohort, Lesion
from .contracts import iter_rows, read_json
from .screening import CSAW_FIELDS, EMBED_CLINICAL, EMBED_IMAGE


def import_lesions(source: Path, mapping: Path, destination: Path) -> None:
    layout = read_json(mapping)
    columns = layout.get("columns")
    required = [field.name for field in fields(Lesion)]
    if not isinstance(columns, dict) or set(columns) != set(required):
        raise ValueError("map every lesion field to a column in the authorized cohort")
    if any(not isinstance(col, str) or not col.strip() for col in columns.values()):
        raise ValueError("invalid source column name")
    dictionaries = layout.get("values", {})
    if not isinstance(dictionaries, dict) or set(dictionaries) - set(required):
        raise ValueError("unknown field in local codebook")
    for lookup in dictionaries.values():
        if not isinstance(lookup, dict) or not all(isinstance(v, str) for v in lookup.values()):
            raise ValueError("value translations must map source strings to study strings")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        header = set(next(csv.reader(stream), []))
    if any(set(schema) <= header for schema in (CSAW_FIELDS, EMBED_CLINICAL, EMBED_IMAGE)):
        raise ValueError("screening release cannot supply the adjudicated repeat-biopsy endpoint")
    if destination.resolve() in {source.resolve(), mapping.resolve()}:
        raise ValueError("converted table must be separate from its source and field map")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "lesions.csv"
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=required)
            writer.writeheader()
            for row in iter_rows(source, list(columns.values()), project=True):
                converted = {field: row[col] for field, col in columns.items()}
                for field, lookup in dictionaries.items():
                    if converted[field] not in lookup:
                        raise ValueError(f"unmapped source value for {field}")
                    converted[field] = lookup[converted[field]]
                writer.writerow(converted)
        Cohort.read(staged)
        os.replace(staged, destination)


def compare_published_counts(cohort: Cohort, cells: Path) -> dict[str, Any]:
    reference = read_json(cells)
    sites = ("A", "B", "C", "D", "E", "F")
    site_counts = Counter(x.site for x in cohort.lesions)
    site_events = Counter(x.site for x in cohort.lesions if x.target > 0)
    partitions = Counter(x.partition for x in cohort.lesions)
    pairs = []

    def record(quantity: str, observed: int, published: int) -> None:
        pairs.append(
            {
                "quantity": quantity,
                "observed": observed,
                "published": published,
                "difference": observed - published,
            }
        )

    record("eligible lesions", len(cohort.lesions), reference["pooled"]["n"])
    record("upgrades", sum(site_events.values()), reference["pooled"]["upgrades"])
    record("subjects", len({x.subject for x in cohort.lesions}), reference["pooled"]["subjects"])
    for site, n, events in zip(sites, reference["site_lesions"], reference["site_upgrades"], strict=True):
        record(f"site {site} lesions", site_counts[site], n)
        record(f"site {site} upgrades", site_events[site], events)
    for partition, count in reference["sets"].items():
        record(partition, partitions[partition], count)
    return {
        "source": "Figure 1 and Table 1",
        "counts": pairs,
        "all_counts_match": all(row["difference"] == 0 for row in pairs),
    }

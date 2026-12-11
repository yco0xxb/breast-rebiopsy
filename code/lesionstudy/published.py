from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .contracts import read_json


@dataclass(frozen=True)
class Comparison:
    location: str
    quantity: str
    reported: float
    derived_low: float
    derived_high: float
    last_place: float
    compatible: bool

    @classmethod
    def rounded(
        cls,
        location: str,
        quantity: str,
        cell: float,
        value: float,
        last_place: float,
        input_uncertainty: float = 0.0,
    ) -> Comparison:
        lower = value - input_uncertainty
        upper = value + input_uncertainty
        half = last_place / 2
        intersects = max(lower, cell - half) <= min(upper, cell + half) + 1e-12
        return cls(location, quantity, cell, lower, upper, last_place, intersects)


def possible_counts(total: int, rate: float, resolution: float) -> list[int]:
    low = max(0, math.ceil(total * (rate - resolution / 2) - 1e-10))
    high = min(total, math.floor(total * (rate + resolution / 2) + 1e-10))
    return list(range(low, high + 1))


def check_flow(cells: dict[str, Any]) -> list[Comparison]:
    counts = cells["site_lesions"]
    upgrades = cells["site_upgrades"]
    sets = cells["sets"]
    pooled = cells["pooled"]
    return [
        Comparison.rounded("Table 1", "pooled lesions", pooled["n"], sum(counts), 0),
        Comparison.rounded("Table 1", "pooled upgrades", pooled["upgrades"], sum(upgrades), 0),
        Comparison.rounded(
            "Fig 1 and Table 1", "A–C lesions", sets["development"] + sets["temporal"], sum(counts[:3]), 0
        ),
        Comparison.rounded("Fig 1 and Table 1", "D–F lesions", sets["external"], sum(counts[3:]), 0),
    ]


def check_bands(cells: dict[str, Any]) -> list[Comparison]:
    band = cells["bands"]
    n = sum(band["counts"])
    result = [Comparison.rounded("Table 3A", "total band size", cells["sets"]["external"], n, 0)]
    for component in ("expected", "observed"):
        subtotal = sum(
            size * rate for size, rate in zip(band["counts"], band[f"{component}_pct"], strict=True)
        )
        result.append(
            Comparison.rounded(
                "Table 3A",
                f"weighted {component} percent",
                band[f"pooled_{component}_pct"],
                subtotal / n,
                0.1,
                0.05,
            )
        )
    return result


def check_net_benefit(cells: dict[str, Any]) -> list[Comparison]:
    n = cells["sets"]["external"]
    upgrades = sum(cells["site_upgrades"][3:])
    pi = upgrades / n
    rates = cells["external_rates"]
    table = cells["net_benefit"]
    result = []
    for threshold, cell in zip(table["thresholds"], table["all"], strict=True):
        odds = threshold / (1 - threshold)
        all_lesions = pi - (1 - pi) * odds
        result.append(
            Comparison.rounded("Eq 1 and Table 3B", f"treat all at {threshold}", cell, all_lesions, 0.001)
        )
    observed = rates["sensitivity"] * pi - (1 - rates["specificity"]) * (1 - pi) * 0.25
    uncertainty = 0.0005 * (pi + (1 - pi) * 0.25)
    result.append(
        Comparison.rounded(
            "Eq 1 and section 2.2", "model at 0.20", table["score_at_020"], observed, 0.0001, uncertainty
        )
    )
    return result


def check_window(cells: dict[str, Any]) -> list[Comparison]:
    data = cells["window"]
    n = data["scored"]
    alerts = data["alerts"]
    tp = data["upgrades"] - data["misses"]
    fp = alerts - tp
    tn = n - data["upgrades"] - fp
    result = []
    for name, official, derived, precision in (
        ("coverage percent", "coverage_pct", 100 * n / data["screened"], 0.1),
        ("alert percent", "alert_pct", 100 * alerts / n, 0.1),
        ("sensitivity", "sensitivity", tp / data["upgrades"], 0.001),
        ("specificity", "specificity", tn / (n - data["upgrades"]), 0.001),
        ("positive predictive value", "ppv", tp / alerts, 0.001),
        ("negative predictive value", "npv", tn / (n - alerts), 0.001),
    ):
        result.append(Comparison.rounded("Table 4", name, data[official], derived, precision))
    result.append(
        Comparison.rounded(
            "Table 4",
            "reading hours",
            data["reading_hours"],
            alerts * data["read_minutes"] / 60,
            0.1,
            alerts * 0.05 / 60,
        )
    )
    referrals = data["repeats_alert"] + data["repeats_other"]
    low_rate = data["repeats_other"] / (n - alerts)
    additional = referrals - n * low_rate
    result.append(
        Comparison.rounded("Section 2.5", "incremental procedures", data["extra_procedures"], additional, 1)
    )
    detected = data["found"] - referrals * (data["repeat_yield_other_pct"] / 100)
    result.append(
        Comparison.rounded(
            "Section 2.5", "incremental detections", data["extra_detected"], detected, 1, referrals * 0.0005
        )
    )
    return result


def integer_consistency(cells: dict[str, Any]) -> list[dict[str, object]]:
    external = cells["external_rates"]
    total = cells["sets"]["external"]
    cases = sum(cells["site_upgrades"][3:])
    data = cells["window"]
    checks = (
        ("Table 2", "external sensitivity", cases, external["sensitivity"], 0.001),
        ("Table 2", "external specificity", total - cases, external["specificity"], 0.001),
        (
            "Table 4",
            "alerted repeat yield",
            data["repeats_alert"],
            data["repeat_yield_alert_pct"] / 100,
            0.001,
        ),
        (
            "Table 4",
            "unalerted repeat yield",
            data["repeats_other"],
            data["repeat_yield_other_pct"] / 100,
            0.001,
        ),
    )
    results = []
    for location, label, n, value, precision in checks:
        possible = possible_counts(n, value, precision)
        results.append(
            {
                "location": location,
                "quantity": label,
                "denominator": n,
                "reported_fraction": value,
                "compatible_integer_numerators": possible,
                "compatible": bool(possible),
            }
        )
    return results


def published_audit(path: Path) -> dict[str, object]:
    cells = read_json(path)
    comparisons = check_flow(cells) + check_bands(cells) + check_net_benefit(cells) + check_window(cells)
    strategy = cells["strategy"]
    extra = strategy["at_020"]["repeat"] - strategy["usual"]["repeat"]
    detected = strategy["at_020"]["found"] - strategy["usual"]["found"]
    comparisons.append(
        Comparison.rounded(
            "Table 5",
            "additional biopsies per additional upgrade",
            strategy["extra_per_detection"],
            extra / detected,
            0.01,
        )
    )
    discrete = integer_consistency(cells)
    return {
        "scope": "Internal arithmetic of printed aggregate cells only. Precision intervals allow rounding at the displayed precision.",
        "comparisons": [asdict(item) for item in comparisons],
        "integer_checks": discrete,
        "incompatible": [item.quantity for item in comparisons if not item.compatible]
        + [item["quantity"] for item in discrete if not item["compatible"]],
    }

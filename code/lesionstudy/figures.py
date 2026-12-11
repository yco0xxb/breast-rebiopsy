from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.stats import norm

from .contracts import DECISIONS, read_json

INK = "#203445"
BLUE = "#25668c"
ORANGE = "#b15e32"
TEAL = "#29816f"
GRAY = "#77828a"


def axes_style(axis: Axes, xlabel: str, ylabel: str) -> None:
    axis.spines["right"].set_visible(False)
    axis.spines["top"].set_visible(False)
    axis.spines["bottom"].set_color(GRAY)
    axis.spines["left"].set_color(GRAY)
    axis.set_xlabel(xlabel, color=INK)
    axis.set_ylabel(ylabel, color=INK)
    axis.tick_params(colors=INK)
    axis.grid(axis="y", linewidth=0.5, color="#dbe3e8")
    axis.set_axisbelow(True)


def save_figure(figure: Figure, path: Path) -> None:
    if path.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("figure output requires PNG, PDF or SVG")
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(figure)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")


def wilson_band(events: int, size: int, coverage: float = 0.95) -> tuple[float, float]:
    if not 0 <= events <= size or size <= 0 or not 0 < coverage < 1:
        raise ValueError("invalid binomial count or coverage")
    z = float(norm.ppf((1 + coverage) / 2))
    rate = events / size
    denom = 1 + z * z / size
    center = (rate + z * z / (2 * size)) / denom
    radius = z * math.sqrt(rate * (1 - rate) / size + z * z / (4 * size * size)) / denom
    return max(0.0, center - radius), min(1.0, center + radius)


def calibration_plot(axis: Axes, bands: Sequence[dict[str, Any]]) -> None:
    points = [b for b in bands if b["n"]]
    if not points:
        raise ValueError("no observed calibration bands")
    x = np.asarray([b["mean_prediction"] for b in points])
    y = np.asarray([b["observed_risk"] for b in points])
    intervals = [wilson_band(b["upgrades"], b["n"]) for b in points]
    errors = np.maximum(
        0.0,
        np.asarray([[value - low, high - value] for value, (low, high) in zip(y, intervals, strict=True)]).T,
    )
    maximum = min(1.0, max(0.2, math.ceil(max(x.max(), max(i[1] for i in intervals)) * 10) / 10))
    axis.plot([0, maximum], [0, maximum], linestyle="--", color=GRAY, linewidth=1.0, label="Identity")
    axis.errorbar(x, y, yerr=errors, fmt="o", capsize=3, color=TEAL, label="Risk bands")
    axis.set_xlim(0, maximum)
    axis.set_ylim(0, maximum)
    axis.legend(frameon=False)
    axes_style(axis, "Mean predicted upgrade probability", "Observed upgrade fraction")


def benefit_plot(axis: Axes, methods: dict[str, Any]) -> None:
    if "adapted" not in methods:
        raise ValueError("missing adapted model in decision panel")
    for name, item in methods.items():
        curve = item["decision_curve"]
        thresholds = [row["threshold"] for row in curve]
        values = [row["model"] for row in curve]
        if sorted(thresholds) != thresholds or len(set(thresholds)) != len(thresholds):
            raise ValueError("decision thresholds must be distinct and ordered")
        axis.plot(
            thresholds,
            values,
            marker=".",
            label=name.replace("_", " "),
            linewidth=2 if name == "adapted" else 1,
            alpha=1 if name == "adapted" else 0.8,
        )
    reference = methods["adapted"]["decision_curve"]
    axis.plot(
        [r["threshold"] for r in reference],
        [r["all"] for r in reference],
        linestyle="--",
        color=ORANGE,
        label="Repeat in all",
    )
    axis.axhline(0, color=GRAY, linewidth=1, label="Repeat in none")
    axis.set_xticks(list(DECISIONS))
    axis.legend(frameon=False, fontsize=7)
    axes_style(axis, "Threshold probability", "Net benefit per lesion")


def external_panels(report: dict[str, Any]) -> Figure:
    fig = Figure(figsize=(9.2, 4.1), layout="constrained")
    left, right = fig.subplots(1, 2)
    calibration_plot(left, report["calibration"]["bands"])
    benefit_plot(right, report["comparison"]["methods"])
    left.set_title("Calibration", loc="left", color=INK)
    right.set_title("Decision curves", loc="left", color=INK)
    return fig


def monthly_panels(report: dict[str, Any]) -> Figure:
    months = sorted(report["months"])
    if not months:
        raise ValueError("no monthly observations")
    panels = [report["months"][month] for month in months]
    x = np.arange(len(months))
    fig = Figure(figsize=(10.4, 3.7), layout="constrained")
    burden, drift, slope = fig.subplots(1, 3)

    def number(value: float | None) -> float:
        return np.nan if value is None else float(value)

    referral = [
        number(item["performance"]["referrals_per_100"]) if item["performance"] else np.nan for item in panels
    ]
    burden.plot(x, referral, marker="o", color=BLUE)
    drift.plot(x, [number(item["psi"]) for item in panels], marker="o", color=TEAL)
    drift.axhline(0.10, linestyle="--", linewidth=1, color=ORANGE)
    slope.plot(x, [number(item.get("slope")) for item in panels], marker="o", color=BLUE)
    slope.axhspan(0.85, 1.15, alpha=0.1, color=TEAL)
    for axis, ylabel in (
        (burden, "Alerts per 100 scored lesions"),
        (drift, "Population stability index"),
        (slope, "Calibration slope"),
    ):
        axis.set_xticks(x, labels=months, rotation=55, ha="right", fontsize=8)
        axes_style(axis, "Accrual month", ylabel)
    return fig


def cohort_panels(report: dict[str, Any]) -> Figure:
    sites = sorted(report["site"])
    if not sites:
        raise ValueError("missing hospital counts")
    records = [report["site"][key] for key in sites]
    positions = np.arange(len(sites))
    fig = Figure(figsize=(8.5, 4), layout="constrained")
    volume, risk = fig.subplots(1, 2)
    totals = np.array([row["lesions"] for row in records])
    cases = np.array([row["upgrades"] for row in records])
    volume.bar(positions, totals - cases, color="#bfd3dd", label="No upgrade")
    volume.bar(positions, cases, bottom=totals - cases, color=TEAL, label="Upgrade")
    volume.legend(frameon=False)
    fractions = cases / totals
    limits = np.array([wilson_band(c, n) for c, n in zip(cases, totals, strict=True)])
    errors = np.maximum(0.0, np.vstack([fractions - limits[:, 0], limits[:, 1] - fractions]))
    risk.errorbar(positions, 100 * fractions, yerr=100 * errors, fmt="o", color=BLUE, capsize=3)
    for axis, ylabel in ((volume, "Eligible index lesions"), (risk, "Upgrade prevalence (%)")):
        axes_style(axis, "Hospital code", ylabel)
        axis.set_xticks(positions, labels=sites)
    return fig


def render(report: Path, kind: str, destination: Path) -> None:
    data = read_json(report)
    if kind == "cohort":
        figure = cohort_panels(data)
    elif kind == "external":
        figure = external_panels(data)
    elif kind == "months":
        figure = monthly_panels(data)
    else:
        raise ValueError("unknown study figure")
    save_figure(figure, destination)
    figure.clear()

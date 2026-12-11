from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime
from pathlib import Path

import numpy as np

from .calibration import fit_logistic_calibration
from .contracts import (
    BANDS,
    GUIDANCE,
    OPERATING_POINT,
    REGIONS,
    STRATA,
    WINDOW_END,
    WINDOW_START,
    between,
    boolean,
    choice,
    day,
    groups,
    integer,
    key,
    ratio,
    rows,
    unique,
)
from .discrimination import Scores, probabilities
from .retrospective import performance


def timepoint(text: str) -> datetime | None:
    if not text:
        return None
    value = datetime.fromisoformat(text)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("event timestamps require explicit timezone")
    return value


def elapsed(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    seconds = (end - start).total_seconds()
    if seconds < 0:
        raise ValueError("event times are reversed")
    return seconds


@dataclass(frozen=True)
class WindowEntry:
    lesion: str
    site: str
    index_day: date
    status: str
    guidance: str
    histology: str
    risk: float | None
    upgraded: bool | None
    released: datetime | None
    written: datetime | None
    review_start: datetime | None
    review_end: datetime | None
    decided: datetime | None
    already_open: bool
    repeat_days: int | None
    repeat_found: bool
    previously_planned: bool
    diagnosis_days: int | None
    attributed_benign: bool
    extra_us: bool
    complication: str

    @classmethod
    def parse(cls, row: dict[str, str]) -> WindowEntry:
        def days(field: str) -> int | None:
            return integer(row[field], field) if row[field] else None

        reason = choice(
            row["status"],
            ("scored", "missing_image", "outside_window", "interface_failure"),
            "accrual status",
        )
        item = cls(
            key(row["lesion"], "lesion"),
            choice(row["site"], REGIONS, "site"),
            day(row["index_day"], "index_day"),
            reason,
            choice(row["guidance"], GUIDANCE, "guidance"),
            choice(row["histology"], STRATA, "histology"),
            between(row["risk"], "risk", 0, 1) if row["risk"] else None,
            boolean(row["upgraded"], "upgraded") if row["upgraded"] else None,
            timepoint(row["released"]),
            timepoint(row["written"]),
            timepoint(row["review_start"]),
            timepoint(row["review_end"]),
            timepoint(row["decided"]),
            boolean(row["already_open"], "already_open"),
            days("repeat_days"),
            boolean(row["repeat_found"], "repeat_found"),
            boolean(row["previously_planned"], "previously_planned"),
            days("diagnosis_days"),
            boolean(row["attributed_benign"], "attributed_benign"),
            boolean(row["extra_us"], "extra_us"),
            choice(row["complication"], ("none", "haematoma", "vasovagal", "other"), "complication"),
        )
        item.validate()
        return item

    def validate(self) -> None:
        in_window = WINDOW_START <= self.index_day <= WINDOW_END
        if self.status == "outside_window" and in_window:
            raise ValueError("exclusion reason conflicts with accrual date")
        if self.status != "outside_window" and not in_window:
            raise ValueError("record outside accrual window")
        if self.status != "scored":
            if self.risk is not None or self.written is not None:
                raise ValueError("excluded record has a written score")
            return
        if self.risk is None or self.upgraded is None:
            raise ValueError("scored record requires risk and adjudicated outcome")
        if self.released is None or self.written is None:
            raise ValueError("scored record requires release and write times")
        elapsed(self.released, self.written)
        elapsed(self.written, self.review_start)
        elapsed(self.review_start, self.review_end)
        elapsed(self.released, self.decided)
        if self.review_end is not None and self.review_start is None:
            raise ValueError("review end without a start")
        if self.repeat_found and (self.repeat_days is None or not self.upgraded):
            raise ValueError("positive repeat procedure lacks outcome or procedure date")
        if self.diagnosis_days is not None and not self.upgraded:
            raise ValueError("diagnosis time without upgrade")
        if self.attributed_benign and (not self.alerted or self.repeat_found or self.repeat_days is None):
            raise ValueError("invalid attribution for benign repeat procedure")
        if self.complication != "none" and self.repeat_days is None:
            raise ValueError("procedure complication with no procedure")

    @property
    def alerted(self) -> bool:
        return self.risk is not None and self.risk >= OPERATING_POINT

    @property
    def referred_60(self) -> bool:
        return self.repeat_days is not None and self.repeat_days <= 60


def read_window(path: Path) -> tuple[WindowEntry, ...]:
    required = [f.name for f in fields(WindowEntry)]
    entries = tuple(WindowEntry.parse(row) for row in rows(path, required))
    unique((r.lesion for r in entries), "window lesion")
    return entries


def distribution(values: Sequence[float]) -> dict[str, int | float | None]:
    if not values:
        return {"n": 0, "median": None, "q25": None, "q75": None, "p95": None}
    q25, median, q75, p95 = np.quantile(values, [0.25, 0.5, 0.75, 0.95])
    return {
        "n": len(values),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "p95": float(p95),
    }


def psi(reference: Sequence[float], current: Sequence[float], smoothing: float = 0.5) -> float:
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("PSI smoothing must be positive")

    def proportions(values: Sequence[float]) -> np.ndarray:
        risk = probabilities(values)
        bins = np.searchsorted(BANDS, risk, side="right")
        counts = np.bincount(bins, minlength=len(BANDS) + 1)
        return (counts + smoothing) / (len(risk) + smoothing * len(counts))

    expected, observed = proportions(reference), proportions(current)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def coverage(entries: Sequence[WindowEntry]) -> dict[str, object]:
    scored = sum(x.status == "scored" for x in entries)
    reasons = Counter(x.status for x in entries if x.status != "scored")
    fraction = ratio(scored, len(entries))
    return {
        "screened": len(entries),
        "scored": scored,
        "exclusions": dict(reasons),
        "coverage": fraction,
        "below_coverage_floor": fraction < 0.7 if fraction is not None else None,
    }


def outcome_arm(entries: Sequence[WindowEntry]) -> dict[str, int | float | None]:
    biopsies = [x for x in entries if x.referred_60]
    found = sum(x.repeat_found for x in biopsies)
    return {
        "scored": len(entries),
        "repeat_60d": len(biopsies),
        "referral_fraction": ratio(len(biopsies), len(entries)),
        "detected": found,
        "yield": ratio(found, len(biopsies)),
    }


def worklist_summary(entries: Sequence[WindowEntry]) -> dict[str, object]:
    alerts = [x for x in entries if x.alerted]

    def intervals(subset: Sequence[WindowEntry], start: str, end: str, divisor: int) -> list[float]:
        observed = [elapsed(getattr(item, start), getattr(item, end)) for item in subset]
        return [value / divisor for value in observed if value is not None]

    write = intervals(entries, "released", "written", 1)
    review = intervals(alerts, "written", "review_start", 60)
    reading = intervals(alerts, "review_start", "review_end", 60)
    decision = intervals(entries, "released", "decided", 3600)
    return {
        "write_seconds": distribution(write),
        "review_start_minutes": distribution(review),
        "decision_hours": distribution(decision),
        "documented_review": ratio(len(reading), len(alerts)),
        "case_already_open": ratio(sum(x.already_open for x in alerts), len(alerts)),
        "timed_reviews": len(reading),
        "total_reading_hours": sum(reading) / 60,
        "mean_timed_read_minutes": ratio(sum(reading), len(reading)),
        "extra_targeted_us_per_100": ratio(100 * sum(x.extra_us for x in entries), len(entries)),
    }


def harms(entries: Sequence[WindowEntry]) -> dict[str, object]:
    missed = [x for x in entries if x.upgraded and not x.alerted]
    delays = [x.diagnosis_days for x in missed if x.diagnosis_days is not None and x.diagnosis_days > 60]
    adverse = Counter(x.complication for x in entries if x.complication != "none")
    return {
        "below_threshold_upgrades": len(missed),
        "already_planned": sum(x.previously_planned for x in missed),
        "missing_diagnosis_interval": sum(x.diagnosis_days is None for x in missed),
        "delayed_per_1000": ratio(1000 * len(delays), len(entries)),
        "delayed_days": distribution(delays),
        "minimum_delayed_days": min(delays, default=None),
        "maximum_delayed_days": max(delays, default=None),
        "benign_attributed": sum(x.attributed_benign for x in entries),
        "complications": dict(adverse),
    }


def incremental_yield(entries: Sequence[WindowEntry]) -> dict[str, float | None]:
    high = [x for x in entries if x.alerted]
    low = [x for x in entries if not x.alerted]
    low_arm = outcome_arm(low)
    referrals = sum(x.referred_60 for x in entries)
    found = sum(x.referred_60 and x.repeat_found for x in entries)
    low_rate = low_arm["referral_fraction"]
    low_yield = low_arm["yield"]
    additional = referrals - low_rate * len(entries) if low_rate is not None else None
    gain = found - referrals * low_yield if low_yield is not None else None
    return {
        "additional_referrals": additional,
        "additional_detections_at_observed_volume": gain,
        "additional_per_detection": (
            ratio(additional, gain) if additional is not None and gain is not None else None
        ),
        "alert_fraction": ratio(len(high), len(entries)),
    }


def governance_panel(entries: Sequence[WindowEntry], reference: Sequence[float]) -> dict[str, object]:
    selected = [x for x in entries if x.status == "scored"]
    by_site = groups([x.site for x in entries])
    reach = {s: coverage([entries[i] for i in indices]) for s, indices in by_site.items()}
    if not selected:
        return {"coverage": coverage(entries), "sites": reach, "performance": None, "psi": None}
    risks = [x.risk for x in selected if x.risk is not None]
    sample = Scores.pair([bool(x.upgraded) for x in selected], risks)
    slope = fit_logistic_calibration(sample).slope
    drift = psi(reference, risks)
    return {
        "coverage": coverage(entries),
        "sites": reach,
        "performance": performance(sample),
        "psi": drift,
        "psi_at_trigger": drift >= 0.10,
        "slope": slope,
        "slope_outside_band": not 0.85 <= slope <= 1.15 if slope is not None else None,
    }


def window_report(entries: Sequence[WindowEntry], reference: Sequence[float]) -> dict[str, object]:
    scored = [x for x in entries if x.status == "scored"]
    if not scored:
        raise ValueError("no scored observations")
    monthly = {}
    for month in range(WINDOW_START.month, WINDOW_END.month + 1):
        subset = [x for x in entries if x.index_day.year == WINDOW_START.year and x.index_day.month == month]
        monthly[f"{WINDOW_START.year}-{month:02}"] = governance_panel(subset, reference)
    return {
        "window": governance_panel(entries, reference),
        "months": monthly,
        "workflow": worklist_summary(scored),
        "harms": harms(scored),
        "alerted": outcome_arm([x for x in scored if x.alerted]),
        "unalerted": outcome_arm([x for x in scored if not x.alerted]),
        "procedure_contrast": incremental_yield(scored),
    }

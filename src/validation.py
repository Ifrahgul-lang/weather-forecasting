"""Physical-plausibility validation for weather observations.

This module answers one question per value: "is this a genuine observation,
a measurement/pipeline error, or a documented exception?" It never removes
rows -- only flags/nulls specific out-of-bound cells -- so preprocessing.py
stays in full control of row-level decisions.

Every function takes a WeatherConfig explicitly. No module-level config
import -- this keeps the module reusable for a different dataset (different
bounds, different sentinel, different high-altitude list) and trivially
testable with a hand-built minimal config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import WeatherConfig

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Structured record of every value validation.py changed, for the audit trail."""

    sentinel_replacements: dict[str, int] = field(default_factory=dict)
    negative_value_violations: dict[str, int] = field(default_factory=dict)
    bound_violations: dict[str, int] = field(default_factory=dict)
    high_altitude_exceptions_preserved: int = 0

    def total_cells_flagged(self) -> int:
        return (
            sum(self.sentinel_replacements.values())
            + sum(self.negative_value_violations.values())
            + sum(self.bound_violations.values())
        )

    def summary(self) -> str:
        lines = ["Validation report:"]
        if self.sentinel_replacements:
            lines.append(f"  Sentinel replacements: {self.sentinel_replacements}")
        if self.negative_value_violations:
            lines.append(f"  Negative-value violations: {self.negative_value_violations}")
        if self.bound_violations:
            lines.append(f"  Physical-bound violations: {self.bound_violations}")
        lines.append(
            f"  High-altitude exceptions preserved (not flagged): "
            f"{self.high_altitude_exceptions_preserved}"
        )
        lines.append(f"  Total cells nulled: {self.total_cells_flagged()}")
        return "\n".join(lines)


def replace_sentinel_values(
    df: pd.DataFrame, cfg: WeatherConfig
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace the configured missing-value sentinel with NaN in every numeric column."""
    df = df.copy()
    counts: dict[str, int] = {}
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        mask = df[col] == cfg.missing_value_sentinel
        n = int(mask.sum())
        if n > 0:
            df.loc[mask, col] = np.nan
            counts[col] = n
    return df, counts


def enforce_non_negative(
    df: pd.DataFrame, cfg: WeatherConfig
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Null out negative values in columns where negatives are physically impossible."""
    df = df.copy()
    counts: dict[str, int] = {}
    for col in cfg.non_negative_columns:
        if col not in df.columns:
            continue
        mask = df[col] < 0
        n = int(mask.sum())
        if n > 0:
            df.loc[mask, col] = np.nan
            counts[col] = n
    return df, counts


def validate_physical_bounds(
    df: pd.DataFrame, cfg: WeatherConfig
) -> tuple[pd.DataFrame, dict[str, int], int]:
    """Null out values outside cfg.physical_bounds, with a configurable exception
    for pressure readings at cfg.pressure_high_altitude.locations.
    """
    df = df.copy()
    counts: dict[str, int] = {}
    preserved_high_altitude = 0

    for col, (low, high) in cfg.physical_bounds.items():
        if col not in df.columns:
            continue

        out_of_bounds = (df[col] < low) | (df[col] > high)

        if col == "pressure_mb" and cfg.pressure_high_altitude.locations:
            is_high_altitude_loc = df.apply(
                lambda row: (row["country"], row["location_name"])
                in cfg.pressure_high_altitude.locations,
                axis=1,
            )
            # The exception is specifically for LOW-side violations (station
            # pressure at elevation legitimately falling below the normal
            # floor). It must NOT rescue high-side violations -- an
            # impossible reading like 3000mb is still impossible regardless
            # of the city, and must stay flagged.
            is_low_side_violation = df[col] < low
            rescued = (
                out_of_bounds
                & is_high_altitude_loc
                & is_low_side_violation
                & (df[col] >= cfg.pressure_high_altitude.floor)
            )
            preserved_high_altitude += int(rescued.sum())
            out_of_bounds = out_of_bounds & ~rescued

        n = int(out_of_bounds.sum())
        if n > 0:
            df.loc[out_of_bounds, col] = np.nan
            counts[col] = n

    return df, counts, preserved_high_altitude


def run_full_validation(
    df: pd.DataFrame, cfg: WeatherConfig
) -> tuple[pd.DataFrame, ValidationReport]:
    """Run the full validation sequence and return the cleaned frame + report.

    Order matters: sentinel replacement first (so the sentinel doesn't get
    treated as a "negative value" violation), then non-negativity, then
    general bounds.
    """
    report = ValidationReport()

    df, sentinel_counts = replace_sentinel_values(df, cfg)
    report.sentinel_replacements = sentinel_counts

    df, negative_counts = enforce_non_negative(df, cfg)
    report.negative_value_violations = negative_counts

    df, bound_counts, preserved = validate_physical_bounds(df, cfg)
    report.bound_violations = bound_counts
    report.high_altitude_exceptions_preserved = preserved

    logger.info(report.summary())
    return df, report

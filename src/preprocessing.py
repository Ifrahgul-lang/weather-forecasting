"""Row-level cleaning: duplicates, documented corrupted rows, datetime
parsing, and temporal feature creation.

Design note: validation.py decides which individual CELLS are physically
implausible and nulls them. This module decides which ROWS to keep/drop and
derives new columns. Keeping the two concerns apart makes each easy to test
and easy to reason about independently.

Every function/class here takes a WeatherConfig explicitly (see
src/config.py) -- nothing is imported as a global, so the same code runs
against a different dataset just by loading a different config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src import validation
from src.config import WeatherConfig

logger = logging.getLogger(__name__)


@dataclass
class CleaningReport:
    """Audit trail of every row-level decision made during cleaning."""

    rows_in: int = 0
    duplicate_rows_dropped: int = 0
    corrupted_glitch_rows_dropped: int = 0
    rows_out: int = 0
    validation_report: validation.ValidationReport | None = None
    known_quirks_flagged: list[tuple[str, str]] = field(default_factory=list)
    locations_meeting_forecast_threshold: int = 0
    locations_total: int = 0
    forecast_threshold_used: int = 0

    def summary(self) -> str:
        lines = [
            "Cleaning report:",
            f"  Rows in:                        {self.rows_in}",
            f"  Duplicate rows dropped:         {self.duplicate_rows_dropped}",
            f"  Corrupted glitch rows dropped:  {self.corrupted_glitch_rows_dropped}",
            f"  Rows out:                       {self.rows_out}",
            f"  Locations total:                {self.locations_total}",
            f"  Locations meeting forecast bar: {self.locations_meeting_forecast_threshold}"
            f" (>= {self.forecast_threshold_used} records)",
        ]
        if self.known_quirks_flagged:
            lines.append(f"  Known unresolved quirks flagged: {self.known_quirks_flagged}")
        if self.validation_report:
            lines.append(self.validation_report.summary())
        return "\n".join(lines)


def drop_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop fully-duplicate rows (identical across every column). Dataset-agnostic."""
    n_before = len(df)
    df = df.drop_duplicates()
    return df, n_before - len(df)


def drop_corrupted_glitch_rows(
    df: pd.DataFrame, cfg: WeatherConfig
) -> tuple[pd.DataFrame, int]:
    """Drop rows matching cfg.corrupted_glitch_rows (exact country+timestamp pairs).

    An empty cfg.corrupted_glitch_rows (e.g. a fresh, un-audited dataset) is a
    valid state -- this simply becomes a no-op.
    """
    if not cfg.corrupted_glitch_rows:
        return df, 0

    n_before = len(df)
    glitch_df = pd.DataFrame(cfg.corrupted_glitch_rows, columns=["country", "last_updated"])
    merged = df.merge(glitch_df, on=["country", "last_updated"], how="left", indicator=True)
    keep_mask = (merged["_merge"] == "left_only").to_numpy()
    df = df.loc[keep_mask].reset_index(drop=True)
    return df, n_before - len(df)


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit local and UTC datetime columns. Dataset-agnostic given the
    standard `last_updated` (local string) / `last_updated_epoch` (UTC seconds)
    schema.
    """
    df = df.copy()
    df["last_updated_local_dt"] = pd.to_datetime(df["last_updated"])
    df["last_updated_utc"] = pd.to_datetime(df["last_updated_epoch"], unit="s", utc=True)
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive calendar features from the LOCAL timestamp (solar-time-relevant)."""
    df = df.copy()
    local = df["last_updated_local_dt"]
    df["year"] = local.dt.year
    df["month"] = local.dt.month
    df["day_of_year"] = local.dt.dayofyear
    df["hour"] = local.dt.hour
    season_map = {12: "winter", 1: "winter", 2: "winter",
                  3: "spring", 4: "spring", 5: "spring",
                  6: "summer", 7: "summer", 8: "summer",
                  9: "autumn", 10: "autumn", 11: "autumn"}
    df["season_nh"] = df["month"].map(season_map).astype("category")
    df["southern_hemisphere"] = df["latitude"] < 0
    return df


def flag_known_quirks(df: pd.DataFrame, cfg: WeatherConfig) -> list[tuple[str, str]]:
    """Return which documented-but-unfixed location quirks from cfg are present in df."""
    present = []
    for country, location in cfg.known_location_quirks:
        if ((df["country"] == country) & (df["location_name"] == location)).any():
            present.append((country, location))
    return present


def count_locations_meeting_threshold(
    df: pd.DataFrame, cfg: WeatherConfig
) -> tuple[int, int]:
    """Return (locations meeting cfg.min_records_for_forecasting, total locations)."""
    counts = df.groupby(["country", "location_name"], observed=True).size()
    total = len(counts)
    meeting = int((counts >= cfg.min_records_for_forecasting).sum())
    return meeting, total


class WeatherDataCleaner:
    """Orchestrates the full cleaning pipeline end to end, driven by an
    injected WeatherConfig rather than a global import. Reuse this class
    unchanged for a different dataset by passing a different config.

    Usage
    -----
    >>> cfg = load_config()  # or a custom settings/known_issues path
    >>> cleaner = WeatherDataCleaner(cfg)
    >>> clean_df, report = cleaner.run(raw_df)
    >>> print(report.summary())
    """

    def __init__(self, cfg: WeatherConfig):
        self.cfg = cfg

    def run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        cfg = self.cfg
        report = CleaningReport(rows_in=len(df), forecast_threshold_used=cfg.min_records_for_forecasting)

        df, n_dupes = drop_duplicate_rows(df)
        report.duplicate_rows_dropped = n_dupes

        df, n_glitch = drop_corrupted_glitch_rows(df, cfg)
        report.corrupted_glitch_rows_dropped = n_glitch

        report.known_quirks_flagged = flag_known_quirks(df, cfg)

        df, validation_report = validation.run_full_validation(df, cfg)
        report.validation_report = validation_report

        df = parse_datetimes(df)
        df = add_temporal_features(df)

        meeting, total = count_locations_meeting_threshold(df, cfg)
        report.locations_meeting_forecast_threshold = meeting
        report.locations_total = total

        report.rows_out = len(df)
        logger.info(report.summary())
        return df, report

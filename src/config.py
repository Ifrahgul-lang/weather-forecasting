"""Configuration loading for the weather-trend-forecasting pipeline.

Design goal: NOTHING dataset-specific lives in Python source. All thresholds,
paths, and known data-quality findings live in config/*.yaml and
config/*.json. src/*.py functions take a WeatherConfig instance as an
explicit argument -- never a module-level import -- so the same code can run
against a different dataset by pointing load_config() at different files,
and so tests can build a minimal WeatherConfig without touching disk at all.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "default_config.yaml"
DEFAULT_KNOWN_ISSUES_PATH = PROJECT_ROOT / "config" / "known_issues.json"


@dataclass(frozen=True)
class PressureHighAltitudeRule:
    floor: float
    locations: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class WeatherConfig:
    """Immutable, fully-resolved configuration passed explicitly to every
    pipeline function. Build one with load_config() rather than constructing
    by hand, except in tests where a minimal instance is built directly.
    """

    random_seed: int
    raw_data_path: Path
    processed_dir: Path
    figures_dir: Path
    min_records_for_forecasting: int
    missing_value_sentinel: float
    columns_to_load: list[str]
    string_columns: list[str]
    category_columns: list[str]
    physical_bounds: dict[str, tuple[float, float]]
    non_negative_columns: list[str]
    pressure_high_altitude: PressureHighAltitudeRule
    corrupted_glitch_rows: list[tuple[str, str]] = field(default_factory=list)
    known_location_quirks: list[tuple[str, str]] = field(default_factory=list)


def _resolve_bounds(raw: dict) -> dict[str, tuple[float, float]]:
    resolved = {}
    for col, (low, high) in raw.items():
        low = float("-inf") if low is None else float(low)
        high = float("inf") if high is None else float(high)
        resolved[col] = (low, high)
    return resolved


def load_config(
    settings_path: Path | str = DEFAULT_SETTINGS_PATH,
    known_issues_path: Path | str | None = DEFAULT_KNOWN_ISSUES_PATH,
) -> WeatherConfig:
    """Build a WeatherConfig from a YAML settings file and an optional JSON
    known-issues file.

    Parameters
    ----------
    settings_path:
        YAML file with paths/thresholds/bounds (see config/default_config.yaml).
    known_issues_path:
        JSON file with dataset-specific findings (corrupted rows, known
        quirks). Pass None to run the pipeline with no known-issues data --
        useful for a fresh dataset that hasn't been audited yet.
    """
    settings_path = Path(settings_path)
    with open(settings_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    project_root = settings_path.resolve().parent.parent

    corrupted_rows: list[tuple[str, str]] = []
    quirks: list[tuple[str, str]] = []
    if known_issues_path is not None:
        known_issues_path = Path(known_issues_path)
        if known_issues_path.exists():
            with open(known_issues_path, encoding="utf-8") as f:
                issues = json.load(f)
            corrupted_rows = [
                tuple(row) for row in issues.get("corrupted_glitch_rows", {}).get("rows", [])
            ]
            quirks = [
                tuple(pair) for pair in issues.get("known_location_quirks", {}).get("pairs", [])
            ]

    pha_raw = raw["pressure_high_altitude"]
    pressure_rule = PressureHighAltitudeRule(
        floor=float(pha_raw["floor"]),
        locations=frozenset(tuple(loc) for loc in pha_raw["locations"]),
    )

    return WeatherConfig(
        random_seed=int(raw["random_seed"]),
        raw_data_path=project_root / raw["paths"]["raw_data"],
        processed_dir=project_root / raw["paths"]["processed_dir"],
        figures_dir=project_root / raw["paths"]["figures_dir"],
        min_records_for_forecasting=int(raw["min_records_for_forecasting"]),
        missing_value_sentinel=float(raw["missing_value_sentinel"]),
        columns_to_load=list(raw["columns_to_load"]),
        string_columns=list(raw["string_columns"]),
        category_columns=list(raw["category_columns"]),
        physical_bounds=_resolve_bounds(raw["physical_bounds"]),
        non_negative_columns=list(raw["non_negative_columns"]),
        pressure_high_altitude=pressure_rule,
        corrupted_glitch_rows=corrupted_rows,
        known_location_quirks=quirks,
    )

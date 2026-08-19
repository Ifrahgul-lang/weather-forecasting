"""Shared fixtures. A minimal WeatherConfig built in-memory (no YAML/JSON on
disk) keeps the test suite fast and decoupled from any specific dataset --
exactly the reusability property the pipeline itself is designed for.
"""

from pathlib import Path

import pytest

from src.config import PressureHighAltitudeRule, WeatherConfig


@pytest.fixture
def minimal_cfg() -> WeatherConfig:
    return WeatherConfig(
        random_seed=42,
        raw_data_path=Path("unused.csv"),
        processed_dir=Path("unused_dir"),
        figures_dir=Path("unused_figs"),
        min_records_for_forecasting=700,
        missing_value_sentinel=-9999,
        columns_to_load=[],
        string_columns=["country", "location_name"],
        category_columns=[],
        physical_bounds={
            "temperature_celsius": (-70.0, 58.0),
            "wind_kph": (0.0, 320.0),
            "gust_kph": (0.0, 320.0),
            "pressure_mb": (870.0, 1090.0),
        },
        non_negative_columns=["air_quality_PM10", "precip_mm"],
        pressure_high_altitude=PressureHighAltitudeRule(
            floor=750.0,
            locations=frozenset({("Ethiopia", "Addis Ababa")}),
        ),
        corrupted_glitch_rows=[("火鸡", "2024-07-13 16:00")],
        known_location_quirks=[("Indonesia", "Laos")],
    )

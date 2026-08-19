"""Unit tests for src/data_loader.py."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import WeatherConfig, PressureHighAltitudeRule
from src.data_loader import load_weather_data


@pytest.fixture
def minimal_loader_cfg(tmp_path) -> WeatherConfig:
    return WeatherConfig(
        random_seed=42,
        raw_data_path=tmp_path / "test_data.csv",
        processed_dir=tmp_path / "processed",
        figures_dir=tmp_path / "figures",
        min_records_for_forecasting=700,
        missing_value_sentinel=-9999,
        columns_to_load=["country", "location_name", "temperature_celsius"],
        string_columns=["country", "location_name"],
        category_columns=[],
        physical_bounds={},
        non_negative_columns=[],
        pressure_high_altitude=PressureHighAltitudeRule(floor=750.0, locations=frozenset()),
        corrupted_glitch_rows=[],
        known_location_quirks=[],
    )


def test_raises_clear_error_when_file_missing(minimal_loader_cfg):
    with pytest.raises(FileNotFoundError, match="Raw data not found"):
        load_weather_data(minimal_loader_cfg)


def test_loads_only_configured_columns(minimal_loader_cfg, tmp_path):
    csv_path = tmp_path / "test_data.csv"
    pd.DataFrame({
        "country": ["Japan"], "location_name": ["Tokyo"],
        "temperature_celsius": [20.0], "extra_column": ["ignored"],
    }).to_csv(csv_path, index=False)

    df = load_weather_data(minimal_loader_cfg)

    assert list(df.columns) == ["country", "location_name", "temperature_celsius"]
    assert "extra_column" not in df.columns


def test_location_name_literally_named_nan_is_not_treated_as_missing(minimal_loader_cfg, tmp_path):
    """The exact landmine documented in the Phase 1 audit: Nan Province,
    Thailand, has location_name == 'Nan'. Pandas' default NA-token list is
    case-sensitive and does NOT include 'Nan' (capital N, lowercase rest),
    but this must be verified, not assumed -- a change to na_values handling
    could silently break this.
    """
    csv_path = tmp_path / "test_data.csv"
    pd.DataFrame({
        "country": ["Thailand", "Japan"],
        "location_name": ["Nan", "Tokyo"],
        "temperature_celsius": [25.0, 20.0],
    }).to_csv(csv_path, index=False)

    df = load_weather_data(minimal_loader_cfg)

    assert df["location_name"].isna().sum() == 0
    assert "Nan" in df["location_name"].to_numpy()


def test_string_columns_use_string_dtype(minimal_loader_cfg, tmp_path):
    csv_path = tmp_path / "test_data.csv"
    pd.DataFrame({
        "country": ["Japan"], "location_name": ["Tokyo"], "temperature_celsius": [20.0],
    }).to_csv(csv_path, index=False)

    df = load_weather_data(minimal_loader_cfg)

    assert df["country"].dtype == "string"
    assert df["location_name"].dtype == "string"


def test_path_override_takes_precedence_over_config_default(minimal_loader_cfg, tmp_path):
    other_path = tmp_path / "other_data.csv"
    pd.DataFrame({
        "country": ["Kenya"], "location_name": ["Nairobi"], "temperature_celsius": [22.0],
    }).to_csv(other_path, index=False)

    df = load_weather_data(minimal_loader_cfg, path=other_path)

    assert df["country"].iloc[0] == "Kenya"

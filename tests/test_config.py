"""Unit tests for src/config.py -- the config loader itself, not the
values it happens to load for this dataset (those are exercised
indirectly by every other test's use of the `minimal_cfg` fixture).
"""

import json

import pytest
import yaml

from src.config import PressureHighAltitudeRule, load_config


MINIMAL_SETTINGS = {
    "random_seed": 7,
    "paths": {"raw_data": "data/raw/x.csv", "processed_dir": "data/processed", "figures_dir": "reports/figures"},
    "min_records_for_forecasting": 500,
    "missing_value_sentinel": -9999,
    "columns_to_load": ["a", "b"],
    "string_columns": ["a"],
    "category_columns": ["b"],
    "physical_bounds": {"temp": [-10.0, 50.0], "wind": [0.0, None]},
    "non_negative_columns": ["wind"],
    "pressure_high_altitude": {"floor": 700.0, "locations": [["CountryX", "CityY"]]},
}


def test_load_config_reads_settings_yaml(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    cfg = load_config(settings_path=settings_path, known_issues_path=None)

    assert cfg.random_seed == 7
    assert cfg.min_records_for_forecasting == 500
    assert cfg.missing_value_sentinel == -9999
    assert cfg.columns_to_load == ["a", "b"]


def test_load_config_resolves_null_bound_to_infinity(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    cfg = load_config(settings_path=settings_path, known_issues_path=None)

    assert cfg.physical_bounds["temp"] == (-10.0, 50.0)
    assert cfg.physical_bounds["wind"][1] == float("inf")


def test_load_config_builds_pressure_rule_as_frozenset(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    cfg = load_config(settings_path=settings_path, known_issues_path=None)

    assert isinstance(cfg.pressure_high_altitude, PressureHighAltitudeRule)
    assert cfg.pressure_high_altitude.floor == 700.0
    assert ("CountryX", "CityY") in cfg.pressure_high_altitude.locations


def test_load_config_with_no_known_issues_path_yields_empty_lists(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    cfg = load_config(settings_path=settings_path, known_issues_path=None)

    assert cfg.corrupted_glitch_rows == []
    assert cfg.known_location_quirks == []


def test_load_config_reads_known_issues_json(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    issues = {
        "corrupted_glitch_rows": {"rows": [["BadCountry", "2024-01-01 00:00"]]},
        "known_location_quirks": {"pairs": [["Indonesia", "Laos"]]},
    }
    issues_path = tmp_path / "issues.json"
    issues_path.write_text(json.dumps(issues))

    cfg = load_config(settings_path=settings_path, known_issues_path=issues_path)

    assert cfg.corrupted_glitch_rows == [("BadCountry", "2024-01-01 00:00")]
    assert cfg.known_location_quirks == [("Indonesia", "Laos")]


def test_load_config_missing_known_issues_file_is_not_an_error(tmp_path):
    """A nonexistent known-issues path (e.g. a fresh, un-audited dataset)
    should degrade gracefully to empty lists, not raise.
    """
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    cfg = load_config(settings_path=settings_path, known_issues_path=tmp_path / "does_not_exist.json")

    assert cfg.corrupted_glitch_rows == []
    assert cfg.known_location_quirks == []


def test_load_config_paths_are_resolved_relative_to_project_root(tmp_path):
    """raw_data_path etc. should be resolved relative to the settings
    file's project root (two levels up), not relative to the current
    working directory -- otherwise `python main.py` would behave
    differently depending on where it's invoked from.
    """
    project_root = tmp_path / "myproject"
    config_dir = project_root / "config"
    config_dir.mkdir(parents=True)
    settings_path = config_dir / "settings.yaml"
    settings_path.write_text(yaml.dump(MINIMAL_SETTINGS))

    cfg = load_config(settings_path=settings_path, known_issues_path=None)

    assert cfg.raw_data_path == project_root / "data" / "raw" / "x.csv"

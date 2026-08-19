"""Unit tests for src/validation.py. Uses the `minimal_cfg` fixture from
conftest.py -- no dependency on the real dataset or its config files.
"""

import numpy as np
import pandas as pd

from src import validation


def test_replace_sentinel_values_nulls_exact_matches_only(minimal_cfg):
    df = pd.DataFrame({
        "air_quality_Carbon_Monoxide": [200.0, -9999, 300.0],
        "air_quality_Sulphur_dioxide": [-9999, 5.0, 6.0],
        "temperature_celsius": [20.0, 21.0, 22.0],
    })
    out, counts = validation.replace_sentinel_values(df, minimal_cfg)

    assert np.isnan(out["air_quality_Carbon_Monoxide"].iloc[1])
    assert np.isnan(out["air_quality_Sulphur_dioxide"].iloc[0])
    assert out["temperature_celsius"].isna().sum() == 0
    assert counts == {"air_quality_Carbon_Monoxide": 1, "air_quality_Sulphur_dioxide": 1}


def test_sentinel_value_is_config_driven_not_hardcoded(minimal_cfg):
    """Changing cfg.missing_value_sentinel must change what gets nulled --
    proves the rule is genuinely config-driven, not a hidden -9999 constant.
    """
    df = pd.DataFrame({"temperature_celsius": [-999.0, 20.0]})
    cfg = minimal_cfg.__class__(**{**minimal_cfg.__dict__, "missing_value_sentinel": -999})

    out, counts = validation.replace_sentinel_values(df, cfg)

    assert np.isnan(out["temperature_celsius"].iloc[0])
    assert counts == {"temperature_celsius": 1}


def test_enforce_non_negative_nulls_negative_concentrations(minimal_cfg):
    df = pd.DataFrame({
        "air_quality_PM10": [10.0, -1848.15, 30.0],
        "precip_mm": [0.0, 5.0, -2.0],
    })
    out, counts = validation.enforce_non_negative(df, minimal_cfg)

    assert np.isnan(out["air_quality_PM10"].iloc[1])
    assert np.isnan(out["precip_mm"].iloc[2])
    assert out["air_quality_PM10"].iloc[0] == 10.0
    assert counts == {"air_quality_PM10": 1, "precip_mm": 1}


def test_physical_bounds_flags_impossible_temperature(minimal_cfg):
    df = pd.DataFrame({
        "country": ["Fiji Islands"],
        "location_name": ["Suva"],
        "temperature_celsius": [79.3],
    })
    out, counts, preserved = validation.validate_physical_bounds(df, minimal_cfg)

    assert np.isnan(out["temperature_celsius"].iloc[0])
    assert counts["temperature_celsius"] == 1
    assert preserved == 0


def test_physical_bounds_preserves_high_altitude_pressure(minimal_cfg):
    df = pd.DataFrame({
        "country": ["Ethiopia"],
        "location_name": ["Addis Ababa"],
        "pressure_mb": [780.0],
    })
    out, counts, preserved = validation.validate_physical_bounds(df, minimal_cfg)

    assert not np.isnan(out["pressure_mb"].iloc[0])
    assert "pressure_mb" not in counts
    assert preserved == 1


def test_physical_bounds_still_flags_impossible_pressure_at_high_altitude_city(minimal_cfg):
    df = pd.DataFrame({
        "country": ["Ethiopia"],
        "location_name": ["Addis Ababa"],
        "pressure_mb": [500.0],
    })
    out, counts, _ = validation.validate_physical_bounds(df, minimal_cfg)

    assert np.isnan(out["pressure_mb"].iloc[0])
    assert counts.get("pressure_mb") == 1


def test_high_altitude_exception_is_config_driven(minimal_cfg):
    """A location NOT in cfg.pressure_high_altitude.locations gets no exception,
    even at the same pressure that would be rescued for a listed location --
    proves the whitelist is genuinely data, not hardcoded logic.
    """
    df = pd.DataFrame({
        "country": ["SomeOtherCountry"],
        "location_name": ["SomeOtherCity"],
        "pressure_mb": [780.0],
    })
    out, counts, preserved = validation.validate_physical_bounds(df, minimal_cfg)

    assert np.isnan(out["pressure_mb"].iloc[0])
    assert counts.get("pressure_mb") == 1
    assert preserved == 0


def test_high_altitude_exception_never_rescues_ceiling_violations(minimal_cfg):
    """Regression test: an impossibly HIGH pressure reading (e.g. 3000mb,
    found for real in the Tehran data during EDA review) must stay flagged
    even at a whitelisted high-altitude city. The exception exists only for
    LOW-side violations (station pressure at elevation); a value like 3000
    satisfying `>= floor` must not be enough to rescue it.
    """
    df = pd.DataFrame({
        "country": ["Ethiopia"],
        "location_name": ["Addis Ababa"],  # whitelisted high-altitude city
        "pressure_mb": [3000.0],  # impossible ceiling violation, not a low reading
    })
    out, counts, preserved = validation.validate_physical_bounds(df, minimal_cfg)

    assert np.isnan(out["pressure_mb"].iloc[0])
    assert counts.get("pressure_mb") == 1
    assert preserved == 0


def test_run_full_validation_produces_report_with_correct_totals(minimal_cfg):
    df = pd.DataFrame({
        "country": ["Fiji Islands", "Burundi"],
        "location_name": ["Suva", "Bujumbura"],
        "temperature_celsius": [79.3, 25.0],
        "wind_kph": [10.0, 2963.2],
        "air_quality_PM10": [-1848.15, 20.0],
    })
    out, report = validation.run_full_validation(df, minimal_cfg)

    assert report.bound_violations.get("temperature_celsius") == 1
    assert report.bound_violations.get("wind_kph") == 1
    assert report.negative_value_violations.get("air_quality_PM10") == 1
    assert report.total_cells_flagged() == 3

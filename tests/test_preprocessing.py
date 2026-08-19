"""Unit tests for src/preprocessing.py. Uses the `minimal_cfg` fixture from
conftest.py -- no dependency on the real dataset or its config files.
"""

import pandas as pd

from src import preprocessing


def test_drop_duplicate_rows_removes_exact_duplicates_only():
    df = pd.DataFrame({
        "country": ["Japan", "Japan", "Kenya"],
        "location_name": ["Tokyo", "Tokyo", "Nairobi"],
        "temperature_celsius": [20.0, 20.0, 25.0],
    })
    out, n_dropped = preprocessing.drop_duplicate_rows(df)

    assert n_dropped == 1
    assert len(out) == 2


def test_drop_corrupted_glitch_rows_removes_only_documented_rows(minimal_cfg):
    df = pd.DataFrame({
        "country": ["火鸡", "Japan", "Kenya"],
        "location_name": ["-Kingdom", "Tokyo", "Nairobi"],
        "last_updated": ["2024-07-13 16:00", "2024-05-16 17:45", "2024-05-16 13:45"],
    })
    out, n_dropped = preprocessing.drop_corrupted_glitch_rows(df, minimal_cfg)

    assert n_dropped == 1
    assert "火鸡" not in out["country"].values
    assert len(out) == 2


def test_drop_corrupted_glitch_rows_is_exact_match_not_country_only(minimal_cfg):
    """A row with a corrupted country string but a DIFFERENT timestamp than the
    documented glitch must NOT be dropped -- the match is on the (country,
    timestamp) pair, not the country alone.
    """
    df = pd.DataFrame({
        "country": ["火鸡"],
        "location_name": ["-Kingdom"],
        "last_updated": ["2025-01-01 00:00"],  # not the documented glitch timestamp
    })
    out, n_dropped = preprocessing.drop_corrupted_glitch_rows(df, minimal_cfg)

    assert n_dropped == 0
    assert len(out) == 1


def test_drop_corrupted_glitch_rows_is_noop_when_cfg_has_no_known_issues(minimal_cfg):
    """A fresh, un-audited dataset (empty corrupted_glitch_rows) must pass
    every row through unchanged -- proves the pipeline degrades gracefully
    rather than assuming this exact dataset's history.
    """
    cfg = minimal_cfg.__class__(**{**minimal_cfg.__dict__, "corrupted_glitch_rows": []})
    df = pd.DataFrame({
        "country": ["火鸡"],
        "location_name": ["-Kingdom"],
        "last_updated": ["2024-07-13 16:00"],
    })
    out, n_dropped = preprocessing.drop_corrupted_glitch_rows(df, cfg)

    assert n_dropped == 0
    assert len(out) == 1


def test_parse_datetimes_creates_local_and_utc_columns():
    df = pd.DataFrame({
        "last_updated": ["2024-05-16 13:15"],
        "last_updated_epoch": [1715848500],  # 2024-05-16 08:45:00 UTC
    })
    out = preprocessing.parse_datetimes(df)

    assert "last_updated_local_dt" in out.columns
    assert "last_updated_utc" in out.columns
    assert out["last_updated_local_dt"].iloc[0] == pd.Timestamp("2024-05-16 13:15")
    assert out["last_updated_utc"].iloc[0].hour == 8


def test_add_temporal_features_derives_season_and_hemisphere():
    df = pd.DataFrame({
        "last_updated_local_dt": [pd.Timestamp("2024-01-15 10:00")],
        "latitude": [-33.87],  # Sydney: southern hemisphere
    })
    out = preprocessing.add_temporal_features(df)

    assert out["month"].iloc[0] == 1
    assert out["season_nh"].iloc[0] == "winter"
    assert out["southern_hemisphere"].iloc[0] == True  # noqa: E712


def test_count_locations_meeting_threshold(minimal_cfg):
    df = pd.DataFrame({
        "country": ["Japan"] * 3 + ["Kenya"],
        "location_name": ["Tokyo"] * 3 + ["Nairobi"],
    })
    meeting, total = preprocessing.count_locations_meeting_threshold(df, minimal_cfg)

    assert total == 2
    assert meeting == 0  # neither reaches cfg.min_records_for_forecasting (700)


def test_count_locations_meeting_threshold_is_config_driven(minimal_cfg):
    """A lower threshold in cfg must change the result -- proves the bar is
    genuinely read from config, not hardcoded.
    """
    cfg = minimal_cfg.__class__(**{**minimal_cfg.__dict__, "min_records_for_forecasting": 2})
    df = pd.DataFrame({
        "country": ["Japan"] * 3 + ["Kenya"],
        "location_name": ["Tokyo"] * 3 + ["Nairobi"],
    })
    meeting, total = preprocessing.count_locations_meeting_threshold(df, cfg)

    assert meeting == 1  # Tokyo (3 records) now clears the lowered bar


def test_flag_known_quirks_detects_documented_case(minimal_cfg):
    df = pd.DataFrame({
        "country": ["Indonesia", "Japan"],
        "location_name": ["Laos", "Tokyo"],
    })
    quirks = preprocessing.flag_known_quirks(df, minimal_cfg)

    assert ("Indonesia", "Laos") in quirks


def test_weather_data_cleaner_runs_end_to_end_with_injected_config(minimal_cfg):
    """Smoke test: WeatherDataCleaner(cfg).run() works with nothing but the
    injected config -- no global state, no disk access, no hidden coupling
    to the real dataset.
    """
    df = pd.DataFrame({
        "country": ["Japan", "火鸡"],
        "location_name": ["Tokyo", "-Kingdom"],
        "last_updated": ["2024-05-16 13:15", "2024-07-13 16:00"],
        "last_updated_epoch": [1715848500, 1720886400],
        "latitude": [35.68, 39.0],
        "temperature_celsius": [20.0, 79.3],
    })
    cleaner = preprocessing.WeatherDataCleaner(minimal_cfg)
    out, report = cleaner.run(df)

    assert report.corrupted_glitch_rows_dropped == 1
    assert len(out) == 1
    assert "last_updated_local_dt" in out.columns

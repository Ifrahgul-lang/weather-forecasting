"""Load weather data efficiently and predictably, driven entirely by config."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import WeatherConfig

logger = logging.getLogger(__name__)


def load_weather_data(cfg: WeatherConfig, path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw weather CSV with selective columns and memory-efficient dtypes.

    Parameters
    ----------
    cfg:
        Resolved WeatherConfig (see src/config.py::load_config). Supplies the
        column list, string/category dtype hints, and default path.
    path:
        Override for cfg.raw_data_path, e.g. to load a different file with
        the same schema without building a new config.

    Returns
    -------
    pd.DataFrame
        Raw (unvalidated, uncleaned) data. String columns (cfg.string_columns)
        are read WITHOUT pandas' default NA-token guessing -- some datasets
        have real values that look like missing-value tokens (e.g. a place
        literally named "Nan"), and this must not be left to convention.
    """
    path = Path(path) if path is not None else cfg.raw_data_path
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Place the source CSV there, or "
            f"pass a different `path` / update paths.raw_data in your config."
        )

    dtype_map = {col: "string" for col in cfg.string_columns}
    dtype_map.update({col: "category" for col in cfg.category_columns})

    df = pd.read_csv(
        path,
        usecols=cfg.columns_to_load,
        dtype=dtype_map,
        keep_default_na=True,
        na_values=[],
    )

    logger.info("Loaded %s rows, %s columns from %s", len(df), len(df.columns), path)
    return df

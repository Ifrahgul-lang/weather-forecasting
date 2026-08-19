"""Phase 3 entrypoint: load config, load raw data, run cleaning, save results.

Run with:  python main.py
To point at a different dataset/config:
    python main.py --settings path/to/settings.yaml --known-issues path/to/issues.json
"""

import argparse
import logging

from src.config import load_config, DEFAULT_SETTINGS_PATH, DEFAULT_KNOWN_ISSUES_PATH
from src.data_loader import load_weather_data
from src.preprocessing import WeatherDataCleaner

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the weather data cleaning pipeline.")
    parser.add_argument("--settings", default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--known-issues", default=DEFAULT_KNOWN_ISSUES_PATH)
    args = parser.parse_args()

    cfg = load_config(settings_path=args.settings, known_issues_path=args.known_issues)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_weather_data(cfg)
    cleaner = WeatherDataCleaner(cfg)
    clean_df, report = cleaner.run(raw_df)

    out_path = cfg.processed_dir / "weather_cleaned.parquet"
    clean_df.to_parquet(out_path, index=False)

    print("\n" + "=" * 70)
    print(report.summary())
    print("=" * 70)
    print(f"\nCleaned data saved to: {out_path}")
    print(f"Shape: {clean_df.shape}")


if __name__ == "__main__":
    main()

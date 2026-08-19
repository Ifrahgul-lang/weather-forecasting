# Data

## Source
`GlobalWeatherRepository.csv` (Kaggle: nelgiriyewithana/global-weather-repository).
Not committed to git (see `.gitignore`) — place the file at `data/raw/GlobalWeatherRepository.csv`
before running `python main.py`.

## Raw data summary
- 158,845 rows x 41 source columns (30 loaded — see `src/config.py::COLUMNS_TO_LOAD`)
- Coverage: 2024-05-16 to 2026-08-12 (818 days, ~2.24 years)
- 286 unique (country, location_name) pairs; ~1 observation/location/day, irregular timing
- `last_updated` = **local time** at the station; `last_updated_epoch` = **UTC**. All
  chronological ordering must use the epoch/UTC column, never the local string.

## Where the numbers below actually live
Nothing in this table is hardcoded in `src/*.py`. Thresholds and physical
bounds live in `config/default_config.yaml`; the specific corrupted-row list
and the Indonesia/Laos quirk live in `config/known_issues.json`. `src/`
contains only the reusable *logic* (how to check a bound, how to drop a
matched row) — it takes a `WeatherConfig` object as an argument everywhere,
so pointing `main.py --settings <other>.yaml --known-issues <other>.json` at
a different weather dataset requires zero code changes.

## Cleaning decisions (see `src/preprocessing.py`, `src/validation.py`)

| Issue | Rows/cells affected | Decision | Why |
|---|---|---|---|
| One-time scraper glitch: mistranslated country names paired with wrong `location_name`, all on 2024-06-25 or 2024-07-13 | 22 rows | **Dropped** (exact country+timestamp match, hardcoded in `config.CORRUPTED_GLITCH_ROWS`) | Not recoverable geography; a documented, dated pipeline bug, not a genuine observation |
| `Indonesia` / `Laos` (814 records, full history) | 814 rows | **Kept, flagged** (`config.KNOWN_LOCATION_QUIRKS`) | Persistent (not one-time) mislabeling — "Laos" is a country, not an Indonesian city — but we lack the information to safely reassign it. Documented as a limitation rather than silently fixed or dropped. |
| `-9999` sentinel in air-quality columns | 2 cells | **Nulled** | Classic missing-value placeholder, not a real reading |
| Negative concentrations (PM10) | 2 cells | **Nulled** | Physically impossible |
| Temperature 79.3°C (Fiji) | 1 cell | **Nulled** | Exceeds the highest air temperature ever recorded (~56.7°C) |
| Wind/gust > 320 kph | 2 cells | **Nulled** | Exceeds the highest surface wind gust ever recorded (~408 kph) with margin; these specific values (2963 kph) are far beyond even that |
| Pressure > 1090 mb or < 870 mb | 3 cells | **Nulled** — *except* at known high-altitude cities | Impossible at sea level; see next row |
| Pressure 750–870 mb at Addis Ababa, Nairobi, Kampala, Kigali, Antananarivo, Windhoek, Mexico City, Tehran | 11 cells | **Preserved, not flagged** | Genuine station-level (non-sea-level-reduced) pressure at elevation — not an error |
| Visibility values clustering on round numbers (16, 19, 21, 23, 24, 32 km) | ~3,558 rows | **Preserved, documented** | Source reports visibility in whole-mile increments converted to km — a measurement-resolution characteristic, not sensor noise. Treat as low-cardinality/ordinal in feature engineering, not continuous. |
| `location_name == "Nan"` (a real town in Thailand) | 817 rows | **Preserved** | Read as a literal string in `data_loader.py` (not pandas' default NA token) — a documented landmine, not an issue |

## Output
`data/processed/weather_cleaned.parquet` — 158,823 rows, produced by `python main.py`.
Regenerate any time; never hand-edited.

## Known limitation
2.24 years of history is insufficient for climate-trend claims. All analysis in this
project describes "observed trend in this dataset," never "climate change."

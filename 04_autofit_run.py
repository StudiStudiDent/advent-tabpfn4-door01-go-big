"""
Launch Autofit session on US flight delay data.
Target: ArrDel15 (binary classification — arrived >= 15 min late)
Metric: ROC AUC

Run after 02_build_features.py has created flights_autofit_sample.csv.

Usage:
    python 04_autofit_run.py
    python 04_autofit_run.py --dry-run
"""
import argparse
import subprocess
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
AUTOFIT_SAMPLE = DATA_DIR / "flights_autofit_sample.csv"

CONTEXT = """
US domestic flight delay prediction (2018-2021 training data, weather-augmented).

Each row is one flight. The target ArrDel15 = 1 means the flight arrived
>= 15 minutes late; ArrDel15 = 0 means on time or early.
Cancelled flights have been removed.

Feature groups:
- Flight metadata: Reporting_Airline (carrier), Origin, Dest, CRSDepTime (HHMM),
  CRSElapsedTime (minutes), Distance, DistanceGroup, Month, DayofMonth, DayOfWeek
- Derived time: dep_hour, arr_hour, is_weekend, is_holiday
- Weather at origin: temp_f, humidity, wind_kts, visibility, precip_in,
  is_rain, is_snow, is_fog, low_visibility, high_wind, severe_weather
- Weather at destination: same set as origin

Ideas to explore:
- Origin×Dest route-level delay rate encoding (some routes systematically late)
- Carrier × time-of-day interaction (some carriers worse in afternoon)
- Weather compound features (origin_high_wind AND dest_is_fog → cascade delays)
- CRSDepTime buckets: early morning / morning / afternoon / evening / red-eye
- Route-level historical delay rate (mean encode per Origin+Dest)
- Cascading delay risk: late-arriving aircraft = higher delay probability
  (proxy: dep_hour vs scheduled turn time)
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not AUTOFIT_SAMPLE.exists():
        print(f"Missing: {AUTOFIT_SAMPLE}")
        print("Run 01_download.py then 02_build_features.py first")
        return

    import pandas as pd
    n = len(pd.read_csv(AUTOFIT_SAMPLE, nrows=0).columns)  # just headers
    print(f"Sample file found, will start Autofit session...")

    cmd = [
        "autofit", "start",
        str(AUTOFIT_SAMPLE),
        "--target", "ArrDel15",
        "--metric", "roc_auc",
        "--iterations", "20",
        "--context", CONTEXT,
    ]

    print("Command: autofit start flights_autofit_sample.csv --target ArrDel15 --metric roc_auc ...")

    if args.dry_run:
        print("\n--dry-run: not starting")
        return

    print("\nStarting Autofit session (runs in background)...")
    subprocess.run(cmd)


if __name__ == "__main__":
    main()

"""
02_build_target.py — Tür 1: Go Big with TabPFN-4

Reads generation_raw.parquet, computes CO₂ intensity per row,
adds time features, and writes the final modeling CSV.

Usage:
    python 02_build_target.py

Output:
    data/co2_modeling.csv   — full dataset ready for TabPFN / Autofit
    data/co2_sample_100k.csv — 100k-row sample for quick experiments
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))
from emission_factors import EMISSION_FACTORS_G_CO2_PER_KWH, compute_co2_intensity

DATA_DIR = Path(__file__).parent / "data"
INPUT_PATH = DATA_DIR / "generation_raw.parquet"
OUTPUT_PATH = DATA_DIR / "co2_modeling.csv"
SAMPLE_PATH = DATA_DIR / "co2_sample_100k.csv"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["year"] = ts.dt.year
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    # Cyclical encoding for hour and month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def main() -> None:
    if not INPUT_PATH.exists():
        sys.exit(f"Input not found: {INPUT_PATH}\nRun 01_download_entso.py first.")

    print(f"Loading {INPUT_PATH} ...")
    df = pd.read_parquet(INPUT_PATH)
    print(f"  Raw shape: {df.shape}")

    # Compute CO₂ intensity row-wise
    gen_cols = [c for c in df.columns if c in EMISSION_FACTORS_G_CO2_PER_KWH]
    print(f"  Generation columns found: {len(gen_cols)}")

    df["co2_intensity_g_per_kwh"] = df[gen_cols].apply(
        lambda row: compute_co2_intensity(row.to_dict()), axis=1
    )

    # Drop rows where we couldn't compute CO₂ (all-zero or missing generation)
    before = len(df)
    df = df.dropna(subset=["co2_intensity_g_per_kwh"])
    df = df[df["co2_intensity_g_per_kwh"] > 0]
    print(f"  Dropped {before - len(df):,} rows with missing/zero generation")

    # Total generation as a feature
    df["total_generation_mw"] = df[gen_cols].sum(axis=1)
    df["renewables_mw"] = df[
        [c for c in gen_cols if any(r in c for r in ["Wind", "Solar", "Hydro", "Geothermal"])]
    ].sum(axis=1)
    df["renewables_share"] = df["renewables_mw"] / df["total_generation_mw"].clip(lower=1)

    # Time features
    df = add_time_features(df)

    # Zone as categorical feature (keep as string, TabPFN handles it)
    # Drop raw timestamp — the model uses the extracted features
    feature_cols = (
        ["zone", "hour", "day_of_week", "month", "year", "is_weekend",
         "hour_sin", "hour_cos", "month_sin", "month_cos",
         "total_generation_mw", "renewables_share"]
        + gen_cols
        + ["co2_intensity_g_per_kwh"]
    )
    df = df[feature_cols].reset_index(drop=True)

    print(f"\nFinal shape: {df.shape}")
    print(f"CO₂ intensity — mean: {df['co2_intensity_g_per_kwh'].mean():.1f} g/kWh, "
          f"std: {df['co2_intensity_g_per_kwh'].std():.1f}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved → {OUTPUT_PATH}")

    # 100k sample (stratified by zone, chronological within zone)
    sample = (
        df.groupby("zone", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), max(1, 100_000 // df["zone"].nunique())),
                                   random_state=42))
        .sample(100_000, random_state=42)
        .reset_index(drop=True)
    )
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Sample (100k) → {SAMPLE_PATH}")


if __name__ == "__main__":
    main()

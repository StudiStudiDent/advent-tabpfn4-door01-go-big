"""
01_download_entso.py — Tür 1: Go Big with TabPFN-4

Downloads Actual Generation Per Production Type from ENTSO-E Transparency Platform
for all available bidding zones, 2015–2024, in hourly resolution.

Requirements:
    pip install entsoe-py pandas pyarrow tqdm

Usage:
    export ENTSOE_API_KEY="your-key-here"
    python 01_download_entso.py

Output:
    data/generation_raw.parquet   (~10–14M rows in wide format)
"""

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from tqdm import tqdm

try:
    from entsoe import EntsoePandasClient
except ImportError:
    sys.exit("Install entsoe-py: pip install entsoe-py pandas pyarrow tqdm")

API_KEY = os.environ.get("ENTSOE_API_KEY", "")
if not API_KEY:
    sys.exit(
        "Set ENTSOE_API_KEY environment variable.\n"
        "Register free at: https://transparency.entsoe.eu/usrm/user/createPublicUser"
    )

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = DATA_DIR / "generation_raw.parquet"

# Bidding zones with good data coverage (ISO 3166-1 alpha-2 or ENTSO-E codes)
BIDDING_ZONES = [
    "10YDE-VE-------2",  # Germany (50Hertz)
    "10YDE-RWENET---I",  # Germany (Amprion)
    "10YDE-EON------1",  # Germany (TenneT)
    "10YFR-RTE------C",  # France
    "10YES-REE------0",  # Spain
    "10YIT-GRTN-----B",  # Italy North
    "10YNL----------L",  # Netherlands
    "10YBE----------2",  # Belgium
    "10YAT-APG------L",  # Austria
    "10YPL-AREA-----S",  # Poland
    "10YCZ-CEPS-----N",  # Czech Republic
    "10YDK-1--------W",  # Denmark West
    "10YDK-2--------M",  # Denmark East
    "10YFI-1--------U",  # Finland
    "10YSE-1--------K",  # Sweden
    "10YNO-0--------C",  # Norway
    "10YCH-SWISSGRIDZ",  # Switzerland
    "10YPT-REN------W",  # Portugal
    "10YRO-TEL------P",  # Romania
    "10YHU-MAVIR----U",  # Hungary
]

START = pd.Timestamp("2015-01-01", tz="Europe/Berlin")
END = pd.Timestamp("2025-01-01", tz="Europe/Berlin")
CHUNK_MONTHS = 3  # download in 3-month chunks to avoid API timeouts


def download_zone(client: EntsoePandasClient, zone: str) -> pd.DataFrame:
    """Download generation mix for one bidding zone, return wide-format DataFrame."""
    frames = []
    current = START
    while current < END:
        next_chunk = min(current + pd.DateOffset(months=CHUNK_MONTHS), END)
        try:
            df = client.query_generation(zone, start=current, end=next_chunk)
            if isinstance(df.columns, pd.MultiIndex):
                # Sum Actual Aggregated + Actual Consumption columns per type
                df = df.xs("Actual Aggregated", level=1, axis=1, drop_level=True)
            df.index.name = "timestamp"
            df["zone"] = zone
            frames.append(df)
        except Exception as exc:
            print(f"  Warning: {zone} {current.date()} – {next_chunk.date()}: {exc}")
        current = next_chunk
        time.sleep(0.3)  # be polite to the API
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames)


def main() -> None:
    client = EntsoePandasClient(api_key=API_KEY)
    all_frames = []

    for zone in tqdm(BIDDING_ZONES, desc="Bidding zones"):
        df = download_zone(client, zone)
        if not df.empty:
            all_frames.append(df)
            print(f"  {zone}: {len(df):,} rows")

    if not all_frames:
        sys.exit("No data downloaded — check API key and connectivity.")

    combined = pd.concat(all_frames, sort=False)
    combined.reset_index(inplace=True)
    combined.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(combined):,} rows → {OUTPUT_PATH}")
    print(f"Columns: {list(combined.columns)}")


if __name__ == "__main__":
    main()

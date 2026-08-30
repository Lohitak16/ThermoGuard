from pathlib import Path
from datetime import date, timedelta
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "firms_raw.csv"
)


# ============================================================
# 2. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv(
    PROJECT_ROOT / ".env"
)

MAP_KEY = os.getenv(
    "FIRMS_MAP_KEY"
)


if not MAP_KEY:

    raise RuntimeError(
        "FIRMS_MAP_KEY not found.\n"
        "Add FIRMS_MAP_KEY=YOUR_KEY to .env"
    )


# ============================================================
# 3. SETTINGS
# ============================================================

# NASA FIRMS sensor
SOURCE = "VIIRS_NOAA20_NRT"


# Maharashtra approximate bounding box
#
# west, south, east, north
#
# This covers Maharashtra and a small surrounding margin.
AREA = "72.5,15.5,80.5,22.2"


# ------------------------------------------------------------
# HISTORICAL PERIOD
# ------------------------------------------------------------
#
# For this first test we use 30 days.
#
# Your current data ends around:
# 2026-08-26
#
# Therefore:
#
# START = 2026-07-28
# END   = 2026-08-26
#
# Later you can extend this.
# ------------------------------------------------------------

START_DATE = date(
    2026,
    5,
    29
)

END_DATE = date(
    2026,
    8,
    26
)


# FIRMS API allows up to 5 days per request.
CHUNK_DAYS = 5


# ============================================================
# 4. NASA FIRMS API
# ============================================================

BASE_URL = (
    "https://firms.modaps.eosdis.nasa.gov/"
    "api/area/csv"
)


# ============================================================
# 5. DOWNLOAD FUNCTION
# ============================================================

def download_chunk(
    start_date,
    days
):

    url = (
        f"{BASE_URL}/"
        f"{MAP_KEY}/"
        f"{SOURCE}/"
        f"{AREA}/"
        f"{days}/"
        f"{start_date.isoformat()}"
    )

    print()
    print(
        f"Downloading "
        f"{start_date} "
        f"for {days} day(s)..."
    )

    response = requests.get(
        url,
        timeout=120
    )

    response.raise_for_status()

    # FIRMS returns CSV text.
    from io import StringIO

    df = pd.read_csv(
        StringIO(
            response.text
        )
    )

    print(
        f"Rows received: {len(df)}"
    )

    return df


# ============================================================
# 6. DOWNLOAD ALL CHUNKS
# ============================================================

all_data = []

current_date = START_DATE


while current_date <= END_DATE:

    remaining_days = (
        END_DATE - current_date
    ).days + 1

    days = min(
        CHUNK_DAYS,
        remaining_days
    )

    try:

        chunk = download_chunk(
            current_date,
            days
        )

        if not chunk.empty:

            all_data.append(
                chunk
            )

    except Exception as e:

        print(
            f"ERROR for {current_date}:"
        )

        print(e)

    current_date += timedelta(
        days=days
    )

    # Small delay between requests
    time.sleep(1)


# ============================================================
# 7. CHECK RESULT
# ============================================================

if not all_data:

    raise RuntimeError(
        "No FIRMS data was downloaded."
    )


df = pd.concat(
    all_data,
    ignore_index=True
)


# ============================================================
# 8. REMOVE DUPLICATES
# ============================================================

df = df.drop_duplicates()


# ============================================================
# 9. SAVE
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 10. REPORT
# ============================================================

print()
print("=" * 60)
print("FIRMS HISTORICAL DOWNLOAD COMPLETE")
print("=" * 60)

print(
    f"Sensor       : {SOURCE}"
)

print(
    f"Area         : {AREA}"
)

print(
    f"Start date   : {START_DATE}"
)

print(
    f"End date     : {END_DATE}"
)

print(
    f"Rows         : {len(df)}"
)

if "acq_date" in df.columns:

    print(
        f"First date   : {df['acq_date'].min()}"
    )

    print(
        f"Last date    : {df['acq_date'].max()}"
    )

    print(
        f"Unique days  : {df['acq_date'].nunique()}"
    )

print()
print(
    f"Saved to:\n{OUTPUT_FILE}"
)

print()
print("Done!")
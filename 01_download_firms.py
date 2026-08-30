"""
01_download_firms.py

SIH ThermoGuard
Satellite Data Module

Purpose:
    Download NASA FIRMS VIIRS thermal anomaly data
    and save it as a raw CSV file.

Author:
    SIH ThermoGuard Team
"""

import os
from pathlib import Path
from io import StringIO

import requests
import pandas as pd
from dotenv import load_dotenv


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

MAP_KEY = os.getenv("FIRMS_MAP_KEY")

if not MAP_KEY:
    raise ValueError(
        "FIRMS_MAP_KEY not found.\n"
        "Please add your NASA FIRMS API key to the .env file."
    )


# ============================================================
# 2. PROJECT SETTINGS
# ============================================================

# Satellite product
# VIIRS NOAA-20 Near Real-Time
PRODUCT = "VIIRS_NOAA20_NRT"

# ------------------------------------------------------------
# Bounding box
#
# Format:
# west, south, east, north
#
# Example below covers a large part of India.
# Change this later to your team's study area.
# ------------------------------------------------------------

BOUNDING_BOX = "68,8,97,37"

# Number of days to download
#
# FIRMS Area API supports up to 5 days per request.
#
# Start with 1 day while testing.
# Later change to 5.
# ------------------------------------------------------------

DAY_RANGE = 1


# ============================================================
# 3. OUTPUT DIRECTORY
# ============================================================

RAW_DIR = Path("data/raw")

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = RAW_DIR / "firms_raw.csv"


# ============================================================
# 4. BUILD FIRMS API URL
# ============================================================

url = (
    f"https://firms.modaps.eosdis.nasa.gov/"
    f"api/area/csv/"
    f"{MAP_KEY}/"
    f"{PRODUCT}/"
    f"{BOUNDING_BOX}/"
    f"{DAY_RANGE}"
)


# ============================================================
# 5. DISPLAY REQUEST INFORMATION
# ============================================================

print("=" * 60)
print("NASA FIRMS DATA DOWNLOAD")
print("=" * 60)

print(f"Satellite product : {PRODUCT}")
print(f"Bounding box      : {BOUNDING_BOX}")
print(f"Days requested    : {DAY_RANGE}")
print(f"Output file       : {OUTPUT_FILE}")

print("\nConnecting to NASA FIRMS...")


# ============================================================
# 6. SEND REQUEST
# ============================================================

try:

    response = requests.get(
        url,
        timeout=60
    )

except requests.exceptions.RequestException as error:

    print("\nERROR: Could not connect to NASA FIRMS.")
    print(error)

    raise SystemExit(1)


# ============================================================
# 7. CHECK RESPONSE
# ============================================================

print("\nHTTP Status:", response.status_code)


if response.status_code != 200:

    print("\nNASA FIRMS returned an error.")

    print("\nResponse:")
    print(response.text)

    raise RuntimeError(
        "FIRMS API request failed."
    )


# ============================================================
# 8. CONVERT CSV RESPONSE TO DATAFRAME
# ============================================================

try:

    df = pd.read_csv(
        StringIO(response.text)
    )

except Exception as error:

    print("\nERROR: Could not convert FIRMS response to DataFrame.")

    print(error)

    raise SystemExit(1)


# ============================================================
# 9. CHECK WHETHER DATA EXISTS
# ============================================================

if df.empty:

    print("\nNo thermal anomalies were found.")

    print(
        "Try increasing DAY_RANGE or changing the bounding box."
    )

    raise SystemExit(0)


# ============================================================
# 10. DISPLAY BASIC INFORMATION
# ============================================================

print("\nDownload successful!")

print("\nNumber of observations:")
print(len(df))

print("\nNumber of columns:")
print(len(df.columns))

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 11. DISPLAY FIRST FIVE RECORDS
# ============================================================

print("\nFirst 5 observations:")
print(df.head())


# ============================================================
# 12. CHECK MISSING VALUES
# ============================================================

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 13. CHECK DUPLICATES
# ============================================================

duplicate_count = df.duplicated().sum()

print("\nDuplicate records:")
print(duplicate_count)


# ============================================================
# 14. SAVE RAW DATA
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("DATA SAVED SUCCESSFULLY")
print("=" * 60)

print(f"\nFile: {OUTPUT_FILE}")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")


# ============================================================
# 15. BASIC SATELLITE STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("BASIC SATELLITE STATISTICS")
print("=" * 60)


# Satellite
if "satellite" in df.columns:

    print("\nSatellite:")
    print(df["satellite"].value_counts())


# Day / Night
if "daynight" in df.columns:

    print("\nDay / Night:")
    print(df["daynight"].value_counts())


# FRP
if "frp" in df.columns:

    print("\nFRP statistics:")

    print(
        df["frp"].describe()
    )


# Confidence
if "confidence" in df.columns:

    print("\nConfidence statistics:")

    # Some FIRMS products can represent confidence
    # differently, so convert only when possible.

    confidence_numeric = pd.to_numeric(
        df["confidence"],
        errors="coerce"
    )

    print(
        confidence_numeric.describe()
    )


# ============================================================
# 16. DATE INFORMATION
# ============================================================

if "acq_date" in df.columns:

    print("\nAcquisition date:")

    print(
        "From:",
        df["acq_date"].min()
    )

    print(
        "To:",
        df["acq_date"].max()
    )


# ============================================================
# 17. FINISHED
# ============================================================

print("\n")
print("=" * 60)
print("FIRMS DOWNLOAD COMPLETE")
print("=" * 60)

print(
    "\nNext step:"
    "\nRun 02_clean_firms.py to clean this raw dataset."
)
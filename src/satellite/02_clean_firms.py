# src\satellite\02_clean_firms.py
"""
02_clean_firms.py

Clean and prepare NASA FIRMS thermal anomaly data.
"""

from pathlib import Path
import pandas as pd


# ============================================================
# 1. FILE PATHS
# ============================================================

INPUT_FILE = Path("data/raw/firms_raw.csv")
OUTPUT_FILE = Path("data/processed/firms_clean.csv")


# ============================================================
# 2. CHECK INPUT FILE
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}\n"
        "Run 01_download_firms.py first."
    )


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 60)
print("NASA FIRMS DATA CLEANING")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)

print("\nOriginal number of rows:", len(df))
print("Original number of columns:", len(df.columns))


# ============================================================
# 4. DISPLAY COLUMNS
# ============================================================

print("\nColumns in dataset:")
print(df.columns.tolist())


# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================

duplicates = df.duplicated().sum()

print("\nDuplicate rows:", duplicates)

df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))


# ============================================================
# 6. CONVERT NUMERIC COLUMNS
# ============================================================

numeric_columns = [
    "latitude",
    "longitude",
    "frp",
    "bright_ti4",
    "bright_ti5",
    "scan",
    "track"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


# ============================================================
# 7. CONVERT DATE
# ============================================================

if "acq_date" in df.columns:

    df["acq_date"] = pd.to_datetime(
        df["acq_date"],
        errors="coerce"
    )


# ============================================================
# 8. CHECK MISSING VALUES
# ============================================================

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 9. REMOVE INVALID COORDINATES
# ============================================================

if "latitude" in df.columns:

    df = df[
        df["latitude"].between(-90, 90)
    ]

if "longitude" in df.columns:

    df = df[
        df["longitude"].between(-180, 180)
    ]


# ============================================================
# 10. CREATE DATETIME
# ============================================================

if "acq_date" in df.columns and "acq_time" in df.columns:

    time_string = (
        df["acq_time"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(4)
    )

    df["datetime"] = pd.to_datetime(
        df["acq_date"].dt.strftime("%Y-%m-%d")
        + " "
        + time_string,
        format="%Y-%m-%d %H%M",
        errors="coerce"
    )


# ============================================================
# 11. CREATE TIME FEATURES
# ============================================================

if "datetime" in df.columns:

    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek


# ============================================================
# 12. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 13. SAVE CLEAN DATA
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLEANING COMPLETE")
print("=" * 60)

print("\nFinal rows:", len(df))
print("Final columns:", len(df.columns))

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nFirst 5 cleaned records:")
print(df.head())

print("\nDone!")
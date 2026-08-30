# src\satellite\03_historical_firms.py
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "firms_clean.csv"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "thermal_events.csv"
)


# ============================================================
# 2. SETTINGS
# ============================================================

# Initial spatial grouping radius.
# 500 meters = 0.5 km
CLUSTER_RADIUS_KM = 0.5

# Minimum number of different detection days to call
# something persistent.
MIN_ACTIVE_DAYS = 3


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading FIRMS data...")

df = pd.read_csv(INPUT_FILE)

print(f"Rows loaded: {len(df)}")


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "latitude",
    "longitude",
    "acq_date"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}\n"
        f"Available columns: {df.columns.tolist()}"
    )


# ============================================================
# 5. CLEAN IMPORTANT COLUMNS
# ============================================================

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df["acq_date"] = pd.to_datetime(
    df["acq_date"],
    errors="coerce"
)


# FRP may or may not exist depending on your dataset.
if "frp" in df.columns:
    df["frp"] = pd.to_numeric(
        df["frp"],
        errors="coerce"
    )


# Confidence may or may not exist.
if "confidence" in df.columns:
    df["confidence"] = pd.to_numeric(
        df["confidence"],
        errors="coerce"
    )


# ============================================================
# 6. REMOVE INVALID LOCATIONS / DATES
# ============================================================

df = df.dropna(
    subset=[
        "latitude",
        "longitude",
        "acq_date"
    ]
)

df = df[
    (df["latitude"] >= -90)
    & (df["latitude"] <= 90)
    & (df["longitude"] >= -180)
    & (df["longitude"] <= 180)
]

print(f"Valid rows: {len(df)}")


# ============================================================
# 7. REMOVE DUPLICATES
# ============================================================

df = df.drop_duplicates()

print(f"Rows after removing duplicates: {len(df)}")


# ============================================================
# 8. SPATIAL CLUSTERING
# ============================================================

print("\nGrouping nearby thermal detections...")

# DBSCAN with haversine distance requires:
# latitude/longitude in radians.

coordinates = np.radians(
    df[
        [
            "latitude",
            "longitude"
        ]
    ].values
)

# Earth radius in kilometers
EARTH_RADIUS_KM = 6371.0088

# Convert our 0.5 km radius into radians
eps = CLUSTER_RADIUS_KM / EARTH_RADIUS_KM

cluster_model = DBSCAN(
    eps=eps,
    min_samples=1,
    metric="haversine"
)

df["cluster_id"] = cluster_model.fit_predict(
    coordinates
)

print(
    f"Thermal clusters found: "
    f"{df['cluster_id'].nunique()}"
)


# ============================================================
# 9. CREATE THERMAL EVENT SUMMARY
# ============================================================

print("\nCreating thermal event summary...")

events = []

for cluster_id, group in df.groupby("cluster_id"):

    # --------------------------------------------------------
    # Basic location
    # --------------------------------------------------------

    latitude = group["latitude"].mean()

    longitude = group["longitude"].mean()

    # --------------------------------------------------------
    # Dates
    # --------------------------------------------------------

    first_detected = group["acq_date"].min()

    last_detected = group["acq_date"].max()

    # --------------------------------------------------------
    # Detection count
    # --------------------------------------------------------

    detection_count = len(group)

    # --------------------------------------------------------
    # Number of unique active days
    # --------------------------------------------------------

    active_days = group["acq_date"].dt.date.nunique()

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    duration_days = (
        last_detected - first_detected
    ).days + 1

    # --------------------------------------------------------
    # FRP statistics
    # --------------------------------------------------------

    if "frp" in group.columns:

        mean_frp = group["frp"].mean()

        max_frp = group["frp"].max()

    else:

        mean_frp = np.nan

        max_frp = np.nan

    # --------------------------------------------------------
    # Confidence statistics
    # --------------------------------------------------------

    if "confidence" in group.columns:

        mean_confidence = (
            group["confidence"].mean()
        )

    else:

        mean_confidence = np.nan

    # --------------------------------------------------------
    # Satellites involved
    # --------------------------------------------------------

    if "satellite" in group.columns:

        satellites = ",".join(
            sorted(
                group["satellite"]
                .dropna()
                .astype(str)
                .unique()
            )
        )

    else:

        satellites = ""

    # --------------------------------------------------------
    # Persistence ratio
    # --------------------------------------------------------

    if duration_days > 0:

        persistence_ratio = (
            active_days / duration_days
        )

    else:

        persistence_ratio = 0

    # --------------------------------------------------------
    # Persistence score
    #
    # This is an initial simple score.
    # We can improve it later.
    # --------------------------------------------------------
active_day_component = min(
    active_days / 30.0,
    1.0
)

detection_component = min(
    detection_count / 30.0,
    1.0
)

persistence_score = (
    active_day_component * 60.0
    +
    detection_component * 40.0
)
    

    # --------------------------------------------------------
    # Persistence classification
    # --------------------------------------------------------

if active_days >= MIN_ACTIVE_DAYS:

        persistence_status = "PERSISTENT"

else:

        persistence_status = "NON_PERSISTENT"

    # --------------------------------------------------------
    # Save event
    # --------------------------------------------------------

events.append(
        {
            "cluster_id": cluster_id,

            "latitude": latitude,

            "longitude": longitude,

            "first_detected": first_detected,

            "last_detected": last_detected,

            "detection_count": detection_count,

            "active_days": active_days,

            "duration_days": duration_days,

            "persistence_ratio": persistence_ratio,

            "persistence_score": persistence_score,

            "persistence_status": persistence_status,

            "mean_frp": mean_frp,

            "max_frp": max_frp,

            "mean_confidence": mean_confidence,

            "satellites": satellites
        }
    )


# ============================================================
# 10. CREATE DATAFRAME
# ============================================================

events_df = pd.DataFrame(events)


# ============================================================
# 11. SORT BY PERSISTENCE
# ============================================================

events_df = events_df.sort_values(
    by=[
        "persistence_score",
        "detection_count"
    ],
    ascending=False
)


# ============================================================
# 12. CREATE EVENT IDs
# ============================================================

events_df = events_df.reset_index(drop=True)

events_df["event_id"] = [
    f"EVENT_{i:05d}"
    for i in range(1, len(events_df) + 1)
]


# Put event_id first
columns = [
    "event_id",
    "latitude",
    "longitude",
    "first_detected",
    "last_detected",
    "detection_count",
    "active_days",
    "duration_days",
    "persistence_ratio",
    "persistence_score",
    "persistence_status",
    "mean_frp",
    "max_frp",
    "mean_confidence",
    "satellites",
    "cluster_id"
]

events_df = events_df[columns]


# ============================================================
# 13. SAVE OUTPUT
# ============================================================

events_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 14. PRINT SUMMARY
# ============================================================

print("\n========================================")
print("HISTORICAL FIRMS PROCESSING COMPLETE")
print("========================================")

print(
    f"Input detections : {len(df)}"
)

print(
    f"Thermal events   : {len(events_df)}"
)

print(
    f"Persistent events: "
    f"{(events_df['persistence_status'] == 'PERSISTENT').sum()}"
)

print(
    f"Output file      : {OUTPUT_FILE}"
)

print("\nTop thermal events:")

print(
    events_df.head(10).to_string(
        index=False
    )
)

print("\nDone!")
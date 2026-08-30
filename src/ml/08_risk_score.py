from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# THERMOGURD - RISK SCORING
# ============================================================

print("=" * 60)
print("THERMOGURD RISK ANALYSIS")
print("=" * 60)


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


thermal_path = PROCESSED_DIR / "thermal_events.csv"
satellite_path = PROCESSED_DIR / "satellite_features.csv"
combined_path = PROCESSED_DIR / "combined_features.csv"
osm_path = PROCESSED_DIR / "events_with_osm.csv"


# ------------------------------------------------------------
# LOAD THERMAL EVENTS
# ------------------------------------------------------------

if not thermal_path.exists():
    raise FileNotFoundError(
        f"Missing file: {thermal_path}"
    )

thermal = pd.read_csv(thermal_path)

print("\nThermal events:", len(thermal))


# ------------------------------------------------------------
# LOAD OPTIONAL FILES
# ------------------------------------------------------------

def load_optional(path, name):
    if path.exists():
        df = pd.read_csv(path)
        print(f"{name}: {len(df)} rows")
        return df

    print(f"{name}: not found")
    return pd.DataFrame()


satellite = load_optional(
    satellite_path,
    "Sentinel-2 features"
)

combined = load_optional(
    combined_path,
    "Combined features"
)

osm = load_optional(
    osm_path,
    "OSM features"
)


# ------------------------------------------------------------
# START WITH THERMAL EVENTS
# ------------------------------------------------------------

df = thermal.copy()


# ------------------------------------------------------------
# MERGE SENTINEL FEATURES
# ------------------------------------------------------------

def merge_by_event_id(base, other, name):

    if other.empty:
        return base

    if "event_id" not in other.columns:
        print(
            f"WARNING: {name} has no event_id. Skipping."
        )
        return base

    # Remove duplicate columns before merge
    useful = other.copy()

    duplicate_cols = [
        c for c in useful.columns
        if c != "event_id" and c in base.columns
    ]

    useful = useful.drop(
        columns=duplicate_cols,
        errors="ignore"
    )

    result = base.merge(
        useful,
        on="event_id",
        how="left"
    )

    print(
        f"Merged {name}: {len(result)} rows"
    )

    return result


df = merge_by_event_id(
    df,
    satellite,
    "Sentinel-2"
)

df = merge_by_event_id(
    df,
    combined,
    "combined features"
)

df = merge_by_event_id(
    df,
    osm,
    "OSM"
)


# ------------------------------------------------------------
# REMOVE POSSIBLE DUPLICATES
# ------------------------------------------------------------

df = df.drop_duplicates(
    subset=["event_id"]
).reset_index(drop=True)


# ------------------------------------------------------------
# NUMERIC CONVERSION
# ------------------------------------------------------------

numeric_columns = [
    "detection_count",
    "active_days",
    "duration_days",
    "persistence_ratio",
    "persistence_score",
    "mean_frp",
    "max_frp",
    "mean_confidence",
    "mean_NDVI",
    "mean_NDBI",
    "valid_pixel_percentage",
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# ============================================================
# 1. PERSISTENCE SCORE
# ============================================================

if "active_days" in df.columns:

    # 30 active days = maximum persistence score
    persistence_component = (
        df["active_days"].fillna(0) / 30 * 100
    )

else:

    persistence_component = pd.Series(
        0,
        index=df.index
    )


persistence_component = persistence_component.clip(
    0,
    100
)


# ============================================================
# 2. FRP SCORE
# ============================================================

if "max_frp" in df.columns:

    frp = df["max_frp"].fillna(0)

elif "mean_frp" in df.columns:

    frp = df["mean_frp"].fillna(0)

else:

    frp = pd.Series(
        0,
        index=df.index
    )


# Use 100 FRP as strong thermal activity
frp_component = (
    frp / 100 * 100
).clip(0, 100)


# ============================================================
# 3. DETECTION FREQUENCY SCORE
# ============================================================

if "detection_count" in df.columns:

    detections = df["detection_count"].fillna(0)

    detection_component = (
        detections / 30 * 100
    ).clip(0, 100)

else:

    detection_component = pd.Series(
        0,
        index=df.index
    )


# ============================================================
# 4. LAND-COVER / VEGETATION SCORE
# ============================================================

if "mean_NDVI" in df.columns:

    ndvi = df["mean_NDVI"].fillna(0.3)

    # Lower vegetation means potentially more built-up/industrial
    ndvi_component = (
        (0.7 - ndvi) / 1.4 * 100
    ).clip(0, 100)

else:

    ndvi_component = pd.Series(
        50,
        index=df.index
    )


# ============================================================
# 5. BUILT-UP SCORE USING NDBI
# ============================================================

if "mean_NDBI" in df.columns:

    ndbi = df["mean_NDBI"].fillna(0)

    ndbi_component = (
        (ndbi + 0.5) / 1.0 * 100
    ).clip(0, 100)

else:

    ndbi_component = pd.Series(
        50,
        index=df.index
    )


# ============================================================
# 6. OSM / INDUSTRIAL CONTEXT
# ============================================================

osm_component = pd.Series(
    0,
    index=df.index,
    dtype=float
)


# Try to automatically identify useful OSM columns.
osm_keywords = [
    "industrial",
    "industry",
    "factory",
    "facility",
    "distance",
    "osm",
    "poi",
    "building",
    "landuse"
]


for col in df.columns:

    col_lower = str(col).lower()

    if any(
        keyword in col_lower
        for keyword in osm_keywords
    ):

        if col in numeric_columns:
            continue

        converted = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        if converted.notna().any():

            # Positive numeric contextual evidence
            normalized = (
                converted - converted.min()
            )

            denominator = (
                converted.max()
                - converted.min()
            )

            if denominator > 0:

                normalized = (
                    normalized / denominator * 100
                )

                osm_component = np.maximum(
                    osm_component,
                    normalized.fillna(0)
                )


# ============================================================
# FINAL RISK SCORE
# ============================================================

df["persistence_component"] = (
    persistence_component.round(2)
)

df["frp_component"] = (
    frp_component.round(2)
)

df["detection_component"] = (
    detection_component.round(2)
)

df["ndvi_component"] = (
    ndvi_component.round(2)
)

df["ndbi_component"] = (
    ndbi_component.round(2)
)

df["osm_component"] = (
    osm_component.round(2)
)


# ------------------------------------------------------------
# WEIGHTED SCORE
# ------------------------------------------------------------

df["risk_score"] = (

    df["persistence_component"] * 0.30

    + df["frp_component"] * 0.25

    + df["detection_component"] * 0.15

    + df["ndvi_component"] * 0.10

    + df["ndbi_component"] * 0.10

    + df["osm_component"] * 0.10

).clip(0, 100).round(2)


# ============================================================
# RISK LEVEL
# ============================================================

def classify_risk(score):

    if score >= 70:
        return "HIGH"

    elif score >= 40:
        return "MEDIUM"

    else:
        return "LOW"


df["risk_level"] = (
    df["risk_score"]
    .apply(classify_risk)
)


# ============================================================
# EXPLANATION
# ============================================================

def generate_reason(row):

    reasons = []

    active_days = row.get(
        "active_days",
        0
    )

    max_frp = row.get(
        "max_frp",
        0
    )

    ndvi = row.get(
        "mean_NDVI",
        np.nan
    )

    ndbi = row.get(
        "mean_NDBI",
        np.nan
    )

    if pd.notna(active_days):

        if active_days >= 10:
            reasons.append(
                "frequent historical thermal activity"
            )

        elif active_days >= 3:
            reasons.append(
                "repeated thermal activity"
            )

    if pd.notna(max_frp):

        if max_frp >= 50:
            reasons.append(
                "high thermal intensity"
            )

        elif max_frp >= 10:
            reasons.append(
                "moderate thermal intensity"
            )

    if pd.notna(ndvi):

        if ndvi < 0.2:
            reasons.append(
                "low vegetation signal"
            )

    if pd.notna(ndbi):

        if ndbi > 0.1:
            reasons.append(
                "built-up/industrial spectral signal"
            )

    if not reasons:
        reasons.append(
            "limited evidence available"
        )

    return "; ".join(reasons)


df["risk_reason"] = df.apply(
    generate_reason,
    axis=1
)


# ============================================================
# SAVE
# ============================================================

output_path = (
    OUTPUT_DIR / "risk_results.csv"
)

df.to_csv(
    output_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("RISK ANALYSIS COMPLETE")
print("=" * 60)

print(
    "\nOutput:",
    output_path
)

print(
    "\nRisk distribution:"
)

print(
    df["risk_level"].value_counts()
)

print(
    "\nResults:"
)

display_columns = [
    "event_id",
    "latitude",
    "longitude",
    "active_days",
    "detection_count",
    "mean_frp",
    "max_frp",
    "mean_NDVI",
    "mean_NDBI",
    "risk_score",
    "risk_level",
    "risk_reason"
]

display_columns = [
    c for c in display_columns
    if c in df.columns
]

print(
    df[display_columns].to_string(
        index=False
    )
)

print("\nDONE.")
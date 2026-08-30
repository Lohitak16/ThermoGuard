from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENTS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "thermal_events.csv"
)

SENTINEL_ROOT = (
    PROJECT_ROOT
    / "data"
    / "sentinel"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "satellite_features.csv"
)


# ============================================================
# LOAD EVENTS
# ============================================================

events = pd.read_csv(EVENTS_FILE)

print("=" * 60)
print("SENTINEL-2 FEATURE EXTRACTION")
print("=" * 60)

print("Thermal events:", len(events))


# ============================================================
# READ AND RESAMPLE BAND
# ============================================================

def read_band_resampled(
    path,
    reference_profile,
    resampling_method
):

    with rasterio.open(path) as src:

        source = src.read(1).astype(
            np.float32
        )

        destination = np.empty(
            (
                reference_profile["height"],
                reference_profile["width"]
            ),
            dtype=np.float32
        )

        reproject(
            source=source,
            destination=destination,

            src_transform=src.transform,
            src_crs=src.crs,

            dst_transform=reference_profile["transform"],
            dst_crs=reference_profile["crs"],

            resampling=resampling_method
        )

    return destination


# ============================================================
# PROCESS EACH EVENT
# ============================================================

results = []


for _, event in events.iterrows():

    event_id = str(event["event_id"])

    print()
    print("=" * 60)
    print("Processing:", event_id)
    print("=" * 60)

    event_dir = (
        SENTINEL_ROOT
        / event_id
    )

    if not event_dir.exists():

        print(
            "Missing directory:",
            event_dir
        )

        continue


    # ========================================================
    # CHECK FILES
    # ========================================================

    required_bands = [
        "B02",
        "B03",
        "B04",
        "B08",
        "B11",
        "B12",
        "SCL"
    ]

    missing = []

    for band in required_bands:

        path = (
            event_dir
            / f"{band}.tif"
        )

        if not path.exists():

            missing.append(band)


    if missing:

        print(
            "Missing bands:",
            ", ".join(missing)
        )

        continue


    # ========================================================
    # USE B04 (10m) AS REFERENCE
    # ========================================================

    reference_path = (
        event_dir
        / "B04.tif"
    )

    with rasterio.open(
        reference_path
    ) as ref:

        reference_profile = ref.profile.copy()

        reference_transform = (
            ref.transform
        )

        reference_crs = ref.crs

        reference_width = ref.width

        reference_height = ref.height


    print()
    print("Reference grid:")
    print(
        reference_width,
        "x",
        reference_height
    )

    print(
        "CRS:",
        reference_crs
    )


    # ========================================================
    # READ BANDS
    # ========================================================

    print()
    print("Reading and aligning bands...")


    B02 = read_band_resampled(
        event_dir / "B02.tif",
        reference_profile,
        Resampling.bilinear
    )

    B03 = read_band_resampled(
        event_dir / "B03.tif",
        reference_profile,
        Resampling.bilinear
    )

    B04 = read_band_resampled(
        event_dir / "B04.tif",
        reference_profile,
        Resampling.bilinear
    )

    B08 = read_band_resampled(
        event_dir / "B08.tif",
        reference_profile,
        Resampling.bilinear
    )

    B11 = read_band_resampled(
        event_dir / "B11.tif",
        reference_profile,
        Resampling.bilinear
    )

    B12 = read_band_resampled(
        event_dir / "B12.tif",
        reference_profile,
        Resampling.bilinear
    )

    # SCL is categorical data.
    # NEVER use bilinear interpolation for SCL.
    SCL = read_band_resampled(
        event_dir / "SCL.tif",
        reference_profile,
        Resampling.nearest
    )


    print("All bands aligned successfully.")


    # ========================================================
    # CONVERT REFLECTANCE
    # ========================================================

    # Sentinel-2 reflectance is normally scaled by 10000.

    if np.nanmax(B02) > 2:

        print(
            "Converting reflectance values..."
        )

        B02 /= 10000.0
        B03 /= 10000.0
        B04 /= 10000.0
        B08 /= 10000.0
        B11 /= 10000.0
        B12 /= 10000.0


    # ========================================================
    # CLOUD / INVALID PIXEL MASK
    # ========================================================

    # Sentinel-2 SCL:
    #
    # 3  = cloud shadow
    # 4  = vegetation
    # 5  = not vegetated
    # 6  = water
    # 7  = unclassified
    # 8  = medium cloud
    # 9  = high cloud
    # 10 = cirrus
    # 11 = snow/ice
    #
    # Keep only useful clear classes.

    valid_mask = np.isin(
        SCL,
        [4, 5, 6, 7]
    )


    # Remove invalid numeric values

    valid_mask &= np.isfinite(B02)
    valid_mask &= np.isfinite(B03)
    valid_mask &= np.isfinite(B04)
    valid_mask &= np.isfinite(B08)
    valid_mask &= np.isfinite(B11)
    valid_mask &= np.isfinite(B12)


    # ========================================================
    # NDVI
    # ========================================================

    ndvi_denominator = (
        B08 + B04
    )

    NDVI = np.full(
        B08.shape,
        np.nan,
        dtype=np.float32
    )

    valid_ndvi = (
        valid_mask
        &
        (ndvi_denominator != 0)
    )

    NDVI[valid_ndvi] = (
        (
            B08[valid_ndvi]
            -
            B04[valid_ndvi]
        )
        /
        (
            B08[valid_ndvi]
            +
            B04[valid_ndvi]
        )
    )


    # ========================================================
    # NDBI
    # ========================================================

    ndbi_denominator = (
        B11 + B08
    )

    NDBI = np.full(
        B08.shape,
        np.nan,
        dtype=np.float32
    )

    valid_ndbi = (
        valid_mask
        &
        (ndbi_denominator != 0)
    )

    NDBI[valid_ndbi] = (
        (
            B11[valid_ndbi]
            -
            B08[valid_ndbi]
        )
        /
        (
            B11[valid_ndbi]
            +
            B08[valid_ndbi]
        )
    )


    # ========================================================
    # STATISTICS FUNCTION
    # ========================================================

    def mean_valid(array):

        values = array[
            valid_mask
        ]

        if len(values) == 0:

            return np.nan

        return float(
            np.nanmean(values)
        )


    def median_valid(array):

        values = array[
            valid_mask
        ]

        if len(values) == 0:

            return np.nan

        return float(
            np.nanmedian(values)
        )


    # ========================================================
    # NDVI / NDBI STATISTICS
    # ========================================================

    valid_ndvi_values = NDVI[
        np.isfinite(NDVI)
    ]

    valid_ndbi_values = NDBI[
        np.isfinite(NDBI)
    ]


    if len(valid_ndvi_values) > 0:

        mean_ndvi = float(
            np.nanmean(
                valid_ndvi_values
            )
        )

    else:

        mean_ndvi = np.nan


    if len(valid_ndbi_values) > 0:

        mean_ndbi = float(
            np.nanmean(
                valid_ndbi_values
            )
        )

    else:

        mean_ndbi = np.nan


    # ========================================================
    # VALID PIXEL PERCENTAGE
    # ========================================================

    total_pixels = (
        valid_mask.size
    )

    valid_pixels = np.sum(
        valid_mask
    )

    valid_percentage = (
        valid_pixels
        /
        total_pixels
        *
        100
    )


    # ========================================================
    # CREATE RESULT
    # ========================================================

    result = {

        "event_id":
            event_id,

        "latitude":
            float(event["latitude"]),

        "longitude":
            float(event["longitude"]),

        "firms_date":
            event["first_detected"],

        "mean_B02":
            mean_valid(B02),

        "mean_B03":
            mean_valid(B03),

        "mean_B04":
            mean_valid(B04),

        "mean_B08":
            mean_valid(B08),

        "mean_B11":
            mean_valid(B11),

        "mean_B12":
            mean_valid(B12),

        "median_B02":
            median_valid(B02),

        "median_B03":
            median_valid(B03),

        "median_B04":
            median_valid(B04),

        "median_B08":
            median_valid(B08),

        "median_B11":
            median_valid(B11),

        "median_B12":
            median_valid(B12),

        "mean_NDVI":
            mean_ndvi,

        "mean_NDBI":
            mean_ndbi,

        "valid_pixel_percentage":
            float(valid_percentage)
    }


    results.append(result)


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print("Feature results:")

    print(
        "Mean B04:",
        result["mean_B04"]
    )

    print(
        "Mean B08:",
        result["mean_B08"]
    )

    print(
        "Mean B11:",
        result["mean_B11"]
    )

    print(
        "Mean NDVI:",
        result["mean_NDVI"]
    )

    print(
        "Mean NDBI:",
        result["mean_NDBI"]
    )

    print(
        "Valid pixels:",
        f"{valid_percentage:.2f}%"
    )


# ============================================================
# SAVE CSV
# ============================================================

if not results:

    raise RuntimeError(
        "No Sentinel-2 features were extracted."
    )


features = pd.DataFrame(
    results
)


OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


features.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUCCESS
# ============================================================

print()
print("=" * 60)
print("SUCCESS!")
print("=" * 60)

print()
print(
    "Satellite features saved to:"
)

print(
    OUTPUT_FILE
)

print()
print(
    "Number of events:",
    len(features)
)

print()
print(
    features.to_string(
        index=False
    )
)
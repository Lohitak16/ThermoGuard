from pathlib import Path

import pandas as pd
import pystac_client
import planetary_computer
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENTS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "thermal_events.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "sentinel"
)


# ============================================================
# 2. LOAD EVENTS
# ============================================================

events = pd.read_csv(EVENTS_FILE)

print("Total thermal events:", len(events))

if events.empty:
    raise RuntimeError("No thermal events found.")


# ============================================================
# 3. SELECT FIRST EVENT
# ============================================================

event = events.iloc[0]

event_id = str(event["event_id"])

latitude = float(event["latitude"])
longitude = float(event["longitude"])

event_date = pd.to_datetime(
    event["first_detected"]
).date()


print()
print("=" * 60)
print("SENTINEL-2 PLANETARY COMPUTER")
print("=" * 60)

print("Event ID:", event_id)
print("Latitude:", latitude)
print("Longitude:", longitude)
print("FIRMS date:", event_date)


# ============================================================
# 4. CREATE APPROXIMATE 1 KM AREA
# ============================================================

delta = 0.005

bbox = [
    longitude - delta,
    latitude - delta,
    longitude + delta,
    latitude + delta
]

print()
print("Search BBox:")
print(bbox)


# ============================================================
# 5. CONNECT TO PLANETARY COMPUTER
# ============================================================

print()
print("Connecting to Microsoft Planetary Computer...")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace
)

print("Connection successful.")


# ============================================================
# 6. SEARCH SENTINEL-2
# ============================================================

search_start = (
    pd.Timestamp(event_date)
    - pd.Timedelta(days=10)
).strftime("%Y-%m-%d")

search_end = (
    pd.Timestamp(event_date)
    + pd.Timedelta(days=10)
).strftime("%Y-%m-%d")

print()
print("Search period:")
print(search_start)
print(search_end)


search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox,
    datetime=f"{search_start}/{search_end}"
)

items = list(search.item_collection())

print()
print("Sentinel-2 scenes found:", len(items))

if not items:
    raise RuntimeError(
        "No Sentinel-2 images found."
    )


# ============================================================
# 7. SELECT BEST SCENE
# ============================================================

target_date = pd.Timestamp(event_date)


def scene_score(item):

    item_date = pd.Timestamp(
        item.datetime
    ).tz_localize(None)

    date_difference = abs(
        (item_date - target_date).total_seconds()
    )

    cloud = item.properties.get(
        "eo:cloud_cover",
        100
    )

    return (
        date_difference,
        cloud
    )


items.sort(key=scene_score)

item = items[0]

print()
print("Selected Sentinel-2 scene:")
print(item.id)

print(
    "Acquisition date:",
    item.datetime
)

print(
    "Cloud cover:",
    item.properties.get(
        "eo:cloud_cover"
    )
)


# ============================================================
# 8. CHECK REQUIRED BANDS
# ============================================================

required_bands = [
    "B02",
    "B03",
    "B04",
    "B08",
    "B11",
    "B12",
    "SCL"
]

print()
print("Checking required bands...")

for band in required_bands:

    if band not in item.assets:

        raise RuntimeError(
            f"Required band missing: {band}"
        )

    print(
        band,
        "OK"
    )


# ============================================================
# 9. CREATE OUTPUT DIRECTORY
# ============================================================

output_dir = (
    OUTPUT_ROOT
    / event_id
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

print()
print("Output directory:")
print(output_dir)


# ============================================================
# 10. DOWNLOAD BANDS
# ============================================================

for band in required_bands:

    output_path = (
        output_dir
        / f"{band}.tif"
    )

    print()
    print("=" * 50)
    print("Downloading:", band)
    print("=" * 50)

    href = item.assets[band].href

    print("Opening remote raster...")

    with rasterio.open(href) as src:

        print(
            "Raster CRS:",
            src.crs
        )

        print(
            "Raster size:",
            src.width,
            "x",
            src.height
        )

        # ----------------------------------------------------
        # Convert WGS84 coordinates to raster CRS
        # ----------------------------------------------------

        raster_bbox = transform_bounds(
            "EPSG:4326",
            src.crs,
            bbox[0],
            bbox[1],
            bbox[2],
            bbox[3]
        )

        print(
            "Raster BBox:",
            raster_bbox
        )

        # ----------------------------------------------------
        # Create pixel window
        # ----------------------------------------------------

        window = from_bounds(
            raster_bbox[0],
            raster_bbox[1],
            raster_bbox[2],
            raster_bbox[3],
            transform=src.transform
        )

        window = window.round_offsets().round_lengths()

        print(
            "Window:",
            window
        )

        print(
            "Window width:",
            window.width
        )

        print(
            "Window height:",
            window.height
        )

        if window.width <= 0 or window.height <= 0:

            raise RuntimeError(
                f"Empty raster window for {band}. "
                "The event may be outside the image."
            )

        # ----------------------------------------------------
        # Read cropped data
        # ----------------------------------------------------

        data = src.read(
            1,
            window=window
        )

        if data.size == 0:

            raise RuntimeError(
                f"No pixels found for {band}."
            )

        # ----------------------------------------------------
        # Create output metadata
        # ----------------------------------------------------

        transform = src.window_transform(
            window
        )

        profile = src.profile.copy()

        profile.update(
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            transform=transform,
            count=1
        )

        # ----------------------------------------------------
        # Save TIFF
        # ----------------------------------------------------

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:

            dst.write(
                data,
                1
            )

    print(
        "Saved:",
        output_path
    )


# ============================================================
# 11. VERIFY FILES
# ============================================================

print()
print("=" * 60)
print("VERIFYING DOWNLOADED FILES")
print("=" * 60)

all_ok = True

for band in required_bands:

    path = (
        output_dir
        / f"{band}.tif"
    )

    if path.exists():

        size = path.stat().st_size

        print(
            f"{band}.tif -> {size:,} bytes"
        )

    else:

        print(
            f"{band}.tif -> MISSING"
        )

        all_ok = False


if not all_ok:

    raise RuntimeError(
        "One or more Sentinel-2 bands are missing."
    )


print()
print("=" * 60)
print("SUCCESS!")
print("=" * 60)

print()
print(
    "Sentinel-2 bands saved to:"
)

print(output_dir)
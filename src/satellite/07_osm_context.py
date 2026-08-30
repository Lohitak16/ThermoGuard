from pathlib import Path
import time

import pandas as pd
import requests


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_FILE = Path(
    "data/processed/combined_features.csv"
)

EVENT_FILE = Path(
    "data/processed/thermal_events.csv"
)

OUTPUT_FILE = Path(
    "data/processed/events_with_osm.csv"
)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

SEARCH_RADIUS = 3000


# ============================================================
# CHECK FILES
# ============================================================

if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        f"Missing: {FEATURE_FILE}"
    )

if not EVENT_FILE.exists():
    raise FileNotFoundError(
        f"Missing: {EVENT_FILE}"
    )


# ============================================================
# LOAD DATA
# ============================================================

features = pd.read_csv(FEATURE_FILE)

events = pd.read_csv(EVENT_FILE)


print("=" * 60)
print("OSM INDUSTRIAL CONTEXT")
print("=" * 60)

print("Feature rows:", len(features))
print("Thermal events:", len(events))


print("\nFeature columns:")
print(features.columns.tolist())

print("\nEvent columns:")
print(events.columns.tolist())


# ============================================================
# GET COORDINATES FROM THERMAL EVENTS
# ============================================================

required_event_columns = [
    "event_id",
    "latitude",
    "longitude"
]

for column in required_event_columns:

    if column not in events.columns:

        raise ValueError(
            f"'{column}' missing from thermal_events.csv"
        )


coordinates = events[
    [
        "event_id",
        "latitude",
        "longitude"
    ]
].copy()


# ============================================================
# MERGE COORDINATES INTO FEATURE DATA
# ============================================================

df = features.drop(
    columns=["latitude", "longitude"],
    errors="ignore"
)

df = df.merge(
    coordinates,
    on="event_id",
    how="left"
)


# ============================================================
# CHECK COORDINATES
# ============================================================

missing_coordinates = df[
    df["latitude"].isna() |
    df["longitude"].isna()
]

if len(missing_coordinates) > 0:

    print(
        "\nWARNING:",
        len(missing_coordinates),
        "events have missing coordinates."
    )

    df = df.dropna(
        subset=[
            "latitude",
            "longitude"
        ]
    )


print(
    "\nEvents available for OSM:",
    len(df)
)


# ============================================================
# OSM QUERY
# ============================================================

def query_osm(latitude, longitude):

    query = f"""
    [out:json][timeout:60];

    (
      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["landuse"="industrial"];

      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["industrial"];

      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["power"="plant"];

      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["man_made"="works"];

      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["man_made"="storage_tank"];

      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["landuse"="quarry"];

      nwr(around:{SEARCH_RADIUS},{latitude},{longitude})
        ["landuse"="mining"];
    );

    out center tags;
    """

    try:

        response = requests.post(
            OVERPASS_URL,
            data=query,
            timeout=90
        )

        response.raise_for_status()

        return response.json().get(
            "elements",
            []
        )

    except Exception as e:

        print("OSM request failed:", e)

        return []


# ============================================================
# PROCESS EVENTS
# ============================================================

osm_results = []


for index, row in df.iterrows():

    event_id = row["event_id"]

    latitude = float(row["latitude"])

    longitude = float(row["longitude"])


    print()
    print("-" * 60)

    print(
        f"Processing {index + 1}/{len(df)}: "
        f"{event_id}"
    )

    print(
        "Location:",
        latitude,
        longitude
    )


    elements = query_osm(
        latitude,
        longitude
    )


    # Counters

    industrial_count = 0
    power_count = 0
    refinery_count = 0
    oil_gas_count = 0
    chemical_count = 0
    steel_count = 0
    quarry_count = 0
    mining_count = 0

    names = []


    # ========================================================
    # ANALYZE OSM ELEMENTS
    # ========================================================

    for element in elements:

        tags = element.get(
            "tags",
            {}
        )


        if tags.get("landuse") == "industrial":

            industrial_count += 1


        if tags.get("power") == "plant":

            power_count += 1


        if tags.get("landuse") == "quarry":

            quarry_count += 1


        if tags.get("landuse") == "mining":

            mining_count += 1


        industrial_type = str(
            tags.get(
                "industrial",
                ""
            )
        ).lower()


        if industrial_type == "refinery":

            refinery_count += 1


        if industrial_type in [
            "oil",
            "gas"
        ]:

            oil_gas_count += 1


        if industrial_type == "chemical":

            chemical_count += 1


        if industrial_type == "steel":

            steel_count += 1


        name = (
            tags.get("name")
            or tags.get("name:en")
        )


        if name:

            names.append(
                str(name)
            )


    # ========================================================
    # INDUSTRIAL SCORE
    # ========================================================

    industrial_score = 0


    if industrial_count > 0:

        industrial_score += 30


    if power_count > 0:

        industrial_score += 20


    if refinery_count > 0:

        industrial_score += 25


    if oil_gas_count > 0:

        industrial_score += 25


    if chemical_count > 0:

        industrial_score += 20


    if steel_count > 0:

        industrial_score += 20


    if quarry_count > 0:

        industrial_score += 15


    if mining_count > 0:

        industrial_score += 15


    industrial_score = min(
        industrial_score,
        100
    )


    # ========================================================
    # SAVE OSM RESULT
    # ========================================================

    osm_results.append({

        "event_id":
            event_id,

        "osm_industrial_count":
            industrial_count,

        "osm_power_plant_count":
            power_count,

        "osm_refinery_count":
            refinery_count,

        "osm_oil_gas_count":
            oil_gas_count,

        "osm_chemical_count":
            chemical_count,

        "osm_steel_count":
            steel_count,

        "osm_quarry_count":
            quarry_count,

        "osm_mining_count":
            mining_count,

        "osm_industrial_score":
            industrial_score,

        "osm_names":
            "; ".join(
                sorted(set(names))
            )[:500]
    })


    print(
        "OSM objects:",
        len(elements)
    )

    print(
        "Industrial score:",
        industrial_score
    )


    # Avoid hammering Overpass

    time.sleep(1)


# ============================================================
# MERGE OSM DATA
# ============================================================

osm_df = pd.DataFrame(
    osm_results
)


final_df = df.merge(
    osm_df,
    on="event_id",
    how="left"
)


# ============================================================
# SAVE
# ============================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print()
print("=" * 60)
print("OSM PROCESSING COMPLETE")
print("=" * 60)

print(
    "Output:",
    OUTPUT_FILE
)

print(
    "Rows:",
    len(final_df)
)


# ============================================================
# SHOW RESULT
# ============================================================

columns_to_show = [
    "event_id",
    "latitude",
    "longitude",
    "osm_industrial_score",
    "osm_industrial_count",
    "osm_power_plant_count",
    "osm_refinery_count",
    "osm_oil_gas_count"
]


available_columns = [
    c for c in columns_to_show
    if c in final_df.columns
]


print()

print(
    final_df[
        available_columns
    ].to_string(index=False)
)
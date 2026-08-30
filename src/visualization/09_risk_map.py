from pathlib import Path
import pandas as pd
import folium


# ============================================================
# THERMOGURD INTERACTIVE RISK MAP
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT = (
    BASE_DIR
    / "data"
    / "output"
    / "risk_results.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "output"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT = (
    OUTPUT_DIR
    / "risk_map.html"
)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(INPUT)

print("=" * 60)
print("THERMOGURD RISK MAP")
print("=" * 60)

print(
    "Events:",
    len(df)
)


# ------------------------------------------------------------
# VALID COORDINATES
# ------------------------------------------------------------

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
)


# ------------------------------------------------------------
# MAP CENTER
# ------------------------------------------------------------

if len(df) > 0:

    center_lat = df["latitude"].mean()
    center_lon = df["longitude"].mean()

else:

    center_lat = 20.0
    center_lon = 75.0


m = folium.Map(
    location=[
        center_lat,
        center_lon
    ],
    zoom_start=7,
    tiles="OpenStreetMap"
)


# ------------------------------------------------------------
# LEGEND COLORS
# ------------------------------------------------------------

risk_colors = {
    "HIGH": "red",
    "MEDIUM": "orange",
    "LOW": "green"
}


# ------------------------------------------------------------
# ADD EVENTS
# ------------------------------------------------------------

for _, row in df.iterrows():

    risk = str(
        row.get(
            "risk_level",
            "LOW"
        )
    ).upper()

    color = risk_colors.get(
        risk,
        "blue"
    )

    event_id = row.get(
        "event_id",
        "UNKNOWN"
    )

    score = row.get(
        "risk_score",
        0
    )

    active_days = row.get(
        "active_days",
        0
    )

    detections = row.get(
        "detection_count",
        0
    )

    frp = row.get(
        "max_frp",
        0
    )

    ndvi = row.get(
        "mean_NDVI",
        "N/A"
    )

    ndbi = row.get(
        "mean_NDBI",
        "N/A"
    )

    reason = row.get(
        "risk_reason",
        "N/A"
    )

    popup_html = f"""
    <div style="width:300px">

    <h3>ThermoGurd</h3>

    <b>Event:</b> {event_id}<br>
    <b>Risk:</b> {risk}<br>
    <b>Risk Score:</b> {score}<br><br>

    <b>Latitude:</b> {row['latitude']:.5f}<br>
    <b>Longitude:</b> {row['longitude']:.5f}<br><br>

    <b>Active Days:</b> {active_days}<br>
    <b>Detections:</b> {detections}<br>
    <b>Maximum FRP:</b> {frp}<br>
    <b>NDVI:</b> {ndvi}<br>
    <b>NDBI:</b> {ndbi}<br><br>

    <b>Reason:</b><br>
    {reason}

    </div>
    """

    folium.CircleMarker(

        location=[
            row["latitude"],
            row["longitude"]
        ],

        radius=9,

        color=color,

        fill=True,

        fill_color=color,

        fill_opacity=0.75,

        popup=folium.Popup(
            popup_html,
            max_width=350
        )

    ).add_to(m)


# ------------------------------------------------------------
# LEGEND
# ------------------------------------------------------------

legend_html = """

<div style="
position: fixed;
bottom: 40px;
left: 40px;
width: 170px;
z-index: 9999;
background-color: white;
border: 2px solid grey;
padding: 10px;
font-size: 14px;
">

<b>ThermoGurd Risk</b><br><br>

<span style="color:red;">●</span>
HIGH<br>

<span style="color:orange;">●</span>
MEDIUM<br>

<span style="color:green;">●</span>
LOW

</div>

"""

m.get_root().html.add_child(
    folium.Element(
        legend_html
    )
)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

m.save(OUTPUT)

print(
    "\nMap saved:"
)

print(OUTPUT)

print("\nDONE.")
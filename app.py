from pathlib import Path
import pandas as pd
import streamlit as st

from streamlit_folium import st_folium
import folium


# ============================================================
# THERMOGURD DASHBOARD
# ============================================================

st.set_page_config(
    page_title="ThermoGurd",
    page_icon="🔥",
    layout="wide"
)


BASE_DIR = Path(__file__).resolve().parent

DATA = (
    BASE_DIR
    / "data"
    / "output"
    / "risk_results.csv"
)


# ============================================================
# TITLE
# ============================================================

st.title(
    "🔥 ThermoGurd"
)

st.subheader(
    "Thermal Source Detection & Risk Assessment"
)

st.markdown(
    """
ThermoGurd combines **VIIRS/FIRMS thermal observations,
Sentinel-2 spectral information and OpenStreetMap context**
to identify and prioritize potentially persistent thermal
sources.
"""
)


# ============================================================
# LOAD DATA
# ============================================================

if not DATA.exists():

    st.error(
        "risk_results.csv not found. "
        "Run 08_risk_score.py first."
    )

    st.stop()


df = pd.read_csv(DATA)


# ============================================================
# STATISTICS
# ============================================================

total_events = len(df)

high_count = (
    df["risk_level"]
    .eq("HIGH")
    .sum()
)

medium_count = (
    df["risk_level"]
    .eq("MEDIUM")
    .sum()
)

low_count = (
    df["risk_level"]
    .eq("LOW")
    .sum()
)

if "active_days" in df.columns:

    persistent_count = (
        df["active_days"]
        .fillna(0)
        .ge(3)
        .sum()
    )

else:

    persistent_count = 0


# ============================================================
# METRICS
# ============================================================

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Thermal Events",
    total_events
)

c2.metric(
    "Potential Persistent",
    persistent_count
)

c3.metric(
    "High Risk",
    high_count
)

c4.metric(
    "Medium Risk",
    medium_count
)

c5.metric(
    "Low Risk",
    low_count
)


st.divider()


# ============================================================
# MAP
# ============================================================

st.header(
    "📍 Thermal Risk Map"
)


map_df = df.dropna(
    subset=[
        "latitude",
        "longitude"
    ]
)


if len(map_df) > 0:

    center_lat = map_df["latitude"].mean()

    center_lon = map_df["longitude"].mean()

else:

    center_lat = 20

    center_lon = 75


m = folium.Map(

    location=[
        center_lat,
        center_lon
    ],

    zoom_start=7,

    tiles="OpenStreetMap"
)


colors = {
    "HIGH": "red",
    "MEDIUM": "orange",
    "LOW": "green"
}


for _, row in map_df.iterrows():

    risk = str(
        row["risk_level"]
    ).upper()

    color = colors.get(
        risk,
        "blue"
    )

    popup = f"""
    <b>ThermoGurd Event</b><br><br>

    Event: {row['event_id']}<br>

    Risk: {risk}<br>

    Score: {row['risk_score']}<br>

    Active Days: {row.get('active_days', 'N/A')}<br>

    Detections: {row.get('detection_count', 'N/A')}<br>

    Max FRP: {row.get('max_frp', 'N/A')}<br>

    NDVI: {row.get('mean_NDVI', 'N/A')}<br>

    NDBI: {row.get('mean_NDBI', 'N/A')}<br>

    Reason:
    {row.get('risk_reason', 'N/A')}
    """

    folium.CircleMarker(

        location=[
            row["latitude"],
            row["longitude"]
        ],

        radius=10,

        color=color,

        fill=True,

        fill_color=color,

        fill_opacity=0.75,

        popup=folium.Popup(
            popup,
            max_width=350
        )

    ).add_to(m)


st_folium(
    m,
    width=None,
    height=600
)


# ============================================================
# RISK TABLE
# ============================================================

st.header(
    "📊 Thermal Events"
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
    c
    for c in display_columns
    if c in df.columns
]


st.dataframe(

    df[
        display_columns
    ].sort_values(
        "risk_score",
        ascending=False
    ),

    use_container_width=True,

    hide_index=True
)


# ============================================================
# RISK DISTRIBUTION
# ============================================================

st.header(
    "📈 Risk Distribution"
)


risk_counts = (
    df["risk_level"]
    .value_counts()
)


st.bar_chart(
    risk_counts
)


# ============================================================
# EVENT DETAILS
# ============================================================

st.header(
    "🔎 Event Investigation"
)


if len(df) > 0:

    selected_event = st.selectbox(

        "Select thermal event",

        df["event_id"].tolist()
    )

    event = df[
        df["event_id"]
        == selected_event
    ].iloc[0]


    a, b, c = st.columns(3)

    a.metric(
        "Risk Score",
        f"{event['risk_score']:.2f}"
    )

    b.metric(
        "Risk Level",
        event["risk_level"]
    )

    c.metric(
        "Active Days",
        event.get(
            "active_days",
            "N/A"
        )
    )


    st.write(
        "**Risk explanation:**",
        event.get(
            "risk_reason",
            "N/A"
        )
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "ThermoGurd — Satellite-Based Thermal Source "
    "Detection and Risk Assessment Prototype"
)
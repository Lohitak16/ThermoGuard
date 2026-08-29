import os
import pandas as pd
import sys

sys.path.append(os.path.dirname(__file__))

from predict import predict_industrial_risk


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "firms_features_osm.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "thermoguard_predictions.csv"
)


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Input rows:", len(df))


# --------------------------------------------------
# Model features
# --------------------------------------------------

feature_columns = [
    "bright_ti4",
    "bright_ti5",
    "frp",
    "thermal_difference",
    "hour",
    "is_night",
    "confidence_score",
    "persistence_days",
    "detection_count"
]


# --------------------------------------------------
# Run predictions
# --------------------------------------------------

predictions = []
probabilities = []
risk_levels = []

for _, row in df.iterrows():

    data = {
        feature: row[feature]
        for feature in feature_columns
    }

    result = predict_industrial_risk(data)

    predictions.append(result["prediction"])
    probabilities.append(result["industrial_probability"])
    risk_levels.append(result["risk_level"])


# --------------------------------------------------
# Add results
# --------------------------------------------------

df["industrial_prediction"] = predictions
df["industrial_probability"] = probabilities
df["risk_level"] = risk_levels


# --------------------------------------------------
# Save
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("Predictions saved to:")
print(OUTPUT_PATH)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\nPrediction distribution:")
print(df["industrial_prediction"].value_counts())

print("\nRisk distribution:")
print(df["risk_level"].value_counts())

print("\nAverage industrial probability:")
print(round(df["industrial_probability"].mean(), 4))
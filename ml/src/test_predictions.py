import os
import sys
import pandas as pd

# Allow importing predict.py from the same directory
sys.path.append(os.path.dirname(__file__))

from predict import predict_industrial_risk


# --------------------------------------------------
# Load real ThermoGuard feature dataset
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "firms_features_osm.csv"
)

df = pd.read_csv(DATA_PATH)

print("Rows loaded:", len(df))
print("Columns:", len(df.columns))


# --------------------------------------------------
# Features required by the model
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
# Test first 10 real detections
# --------------------------------------------------

print("\nThermoGuard predictions")
print("=" * 60)

for i, row in df.head(10).iterrows():

    data = {
        feature: row[feature]
        for feature in feature_columns
    }

    result = predict_industrial_risk(data)

    print(
        f"Point {i + 1}: "
        f"Prediction={result['prediction']}, "
        f"Probability={result['industrial_probability']:.2%}, "
        f"Risk={result['risk_level']}"
    )
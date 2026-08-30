import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

INPUT = "data/processed/combined_features.csv"
OUTPUT = "data/processed/final_risk_predictions.csv"
MODEL = "data/processed/risk_model.joblib"

df = pd.read_csv(INPUT)

print("=" * 60)
print("THERMOGURD RISK MODEL")
print("=" * 60)

print("Rows:", len(df))
print("Columns:", list(df.columns))

# ------------------------------------------------------------
# Find useful numeric features automatically
# ------------------------------------------------------------

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

exclude = {
    "latitude",
    "longitude",
    "cluster_id"
}

features = [
    c for c in numeric_cols
    if c not in exclude
]

print("\nFeatures used:")
for f in features:
    print(" ", f)

if not features:
    raise RuntimeError("No numeric features available.")

X = df[features].copy()

# ------------------------------------------------------------
# Clean missing values
# ------------------------------------------------------------

X = X.replace([np.inf, -np.inf], np.nan)

for col in X.columns:
    X[col] = X[col].fillna(X[col].median())

# ------------------------------------------------------------
# Create rule-based risk target
# ------------------------------------------------------------

risk_score = np.zeros(len(df), dtype=float)

for col in X.columns:

    values = X[col].to_numpy(dtype=float)

    minimum = np.nanmin(values)
    maximum = np.nanmax(values)

    if maximum > minimum:
        normalized = (values - minimum) / (maximum - minimum)
        risk_score += normalized

if len(features) > 0:
    risk_score = risk_score / len(features)

# 0-1 -> 0-100
risk_score = risk_score * 100

df["risk_score"] = np.round(risk_score, 2)

df["risk_level"] = pd.cut(
    df["risk_score"],
    bins=[-1, 33, 66, 101],
    labels=["LOW", "MEDIUM", "HIGH"]
)

# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT, index=False)

# ------------------------------------------------------------
# Save a simple model artifact
# ------------------------------------------------------------

y = (df["risk_score"] >= 66).astype(int)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

joblib.dump(
    {
        "model": model,
        "features": features
    },
    MODEL
)

print("\nSaved:")
print(OUTPUT)
print(MODEL)

print("\nRisk distribution:")
print(df["risk_level"].value_counts())

print("\nFinal results:")
cols = [
    c for c in [
        "event_id",
        "latitude",
        "longitude",
        "risk_score",
        "risk_level"
    ]
    if c in df.columns
]

print(df[cols].to_string(index=False))

print("\nMODEL COMPLETE")
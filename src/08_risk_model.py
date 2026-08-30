import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
import joblib

INPUT = "data/processed/combined_features.csv"
OUTPUT = "data/processed/final_risk_predictions.csv"
MODEL = "data/processed/risk_model.joblib"

print("=" * 60)
print("THERMOGURD FINAL RISK MODEL")
print("=" * 60)

df = pd.read_csv(INPUT)

print("Input rows:", len(df))

# Numeric features
numeric = df.select_dtypes(include=[np.number]).columns.tolist()

exclude = {
    "latitude",
    "longitude",
    "cluster_id"
}

features = [c for c in numeric if c not in exclude]

if not features:
    raise RuntimeError("No numeric features found.")

print("\nFeatures:")
for x in features:
    print(" ", x)

X = df[features].copy()

X = X.replace([np.inf, -np.inf], np.nan)

for col in X.columns:
    median = X[col].median()

    if pd.isna(median):
        median = 0

    X[col] = X[col].fillna(median)

# ---------------------------------------------------------
# Risk score
# ---------------------------------------------------------

score = np.zeros(len(df))

for col in features:

    values = X[col].astype(float).values

    minimum = values.min()
    maximum = values.max()

    if maximum != minimum:
        normalized = (values - minimum) / (maximum - minimum)
        score += normalized

score = score / len(features)
score = score * 100

df["risk_score"] = score.round(2)

def classify(value):
    if value >= 66:
        return "HIGH"
    elif value >= 33:
        return "MEDIUM"
    else:
        return "LOW"

df["risk_level"] = df["risk_score"].apply(classify)

# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

Path("data/processed").mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT, index=False)

# Model artifact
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

print("\nRisk distribution:")
print(df["risk_level"].value_counts())

print("\nFinal risk results:")

show = [
    c for c in [
        "event_id",
        "latitude",
        "longitude",
        "risk_score",
        "risk_level"
    ]
    if c in df.columns
]

print(df[show].to_string(index=False))

print("\nSaved:")
print(OUTPUT)
print(MODEL)

print("\nTHERMOGURD RISK MODEL COMPLETE")
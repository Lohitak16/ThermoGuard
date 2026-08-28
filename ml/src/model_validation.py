import os
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# ThermoGuard AI - Model Validation
# ============================================================


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "firms_features_osm.csv"
)


# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ------------------------------------------------------------
# Create weak labels
# ------------------------------------------------------------
#
# Same concept used during our earlier ML work:
#
# persistent  -> industrial
# repeated    -> industrial
# single      -> transient/other unless strong thermal signal
#
# We use the features already present in the dataset.
# ------------------------------------------------------------

df["weak_label"] = (
    (
        (df["persistence_category"].isin(
            ["repeated", "persistent"]
        ))
        |
        (
            (df["frp"] >= 5)
            &
            (df["thermal_difference"] >= 30)
        )
    )
    .astype(int)
)


# ------------------------------------------------------------
# Display target distribution
# ------------------------------------------------------------

print("\nWeak label distribution:")
print(df["weak_label"].value_counts())


# ------------------------------------------------------------
# Features
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Check required columns
# ------------------------------------------------------------

required_columns = feature_columns + [
    "weak_label"
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ------------------------------------------------------------
# Prepare X and y
# ------------------------------------------------------------

X = df[feature_columns]

y = df["weak_label"]


print("\nFeature matrix:", X.shape)

print("\nTarget distribution:")
print(
    y.value_counts()
    .rename(
        index={
            0: "Transient/Other",
            1: "Potential Industrial"
        }
    )
)


# ------------------------------------------------------------
# Create Random Forest
# ------------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)


# ------------------------------------------------------------
# 5-Fold Stratified Cross Validation
# ------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)


# ------------------------------------------------------------
# Cross-validation results
# ------------------------------------------------------------

print("\nCross-validation accuracy")
print("--------------------------")

for i, score in enumerate(
    scores,
    start=1
):
    print(
        f"Fold {i}: {score:.4f}"
    )


print(
    f"\nMean accuracy: {scores.mean():.4f}"
)

print(
    f"Standard deviation: {scores.std():.4f}"
)


# ------------------------------------------------------------
# Train model on complete dataset
# ------------------------------------------------------------

model.fit(X, y)


# ------------------------------------------------------------
# Training predictions
# ------------------------------------------------------------

predictions = model.predict(X)


# ------------------------------------------------------------
# Classification report
# ------------------------------------------------------------

print("\nClassification report")
print("---------------------")

print(
    classification_report(
        y,
        predictions,
        target_names=[
            "Transient/Other",
            "Potential Industrial"
        ]
    )
)


# ------------------------------------------------------------
# Confusion matrix
# ------------------------------------------------------------

print("\nConfusion Matrix")
print("----------------")

print(
    confusion_matrix(
        y,
        predictions
    )
)


# ------------------------------------------------------------
# Feature importance
# ------------------------------------------------------------

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)


print("\nFeature Importance")
print("------------------")

print(
    importance.to_string(
        index=False
    )
)
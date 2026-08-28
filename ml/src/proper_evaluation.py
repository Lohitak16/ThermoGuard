import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ============================================================
# ThermoGuard - Proper Baseline Evaluation
# ============================================================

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
# Load data
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ------------------------------------------------------------
# Recreate the weak label
# ------------------------------------------------------------

df["weak_label"] = (
    (
        df["persistence_category"].isin(
            ["repeated", "persistent"]
        )
    )
    |
    (
        (df["frp"] >= 5)
        &
        (df["thermal_difference"] >= 30)
    )
).astype(int)


print("\nWeak-label distribution:")
print(df["weak_label"].value_counts())


# ------------------------------------------------------------
# ML features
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


X = df[feature_columns]
y = df["weak_label"]


# ------------------------------------------------------------
# Train/test split
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTrain samples:", len(X_train))
print("Test samples:", len(X_test))


# ------------------------------------------------------------
# Train Random Forest
# ------------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

auc = roc_auc_score(
    y_test,
    y_prob
)


# ------------------------------------------------------------
# Print metrics
# ------------------------------------------------------------

print("\n========================================")
print("THERMOGUARD MODEL EVALUATION")
print("========================================")

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

print(
    f"ROC-AUC  : {auc:.4f}"
)


# ------------------------------------------------------------
# Classification report
# ------------------------------------------------------------

print("\nClassification Report")
print("---------------------")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Transient/Other",
            "Potential Industrial"
        ],
        zero_division=0
    )
)


# ------------------------------------------------------------
# Confusion matrix
# ------------------------------------------------------------

print("\nConfusion Matrix")
print("----------------")

print(
    confusion_matrix(
        y_test,
        y_pred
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
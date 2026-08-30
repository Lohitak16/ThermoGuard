import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]

pred_path = BASE / "data" / "processed" / "final_risk_predictions.csv"
event_path = BASE / "data" / "processed" / "persistent_events.csv"

print("=" * 60)
print("FIXING FINAL RISK PREDICTIONS")
print("=" * 60)

# Load files
pred = pd.read_csv(pred_path)
events = pd.read_csv(event_path)

print("Prediction rows:", len(pred))
print("Prediction columns:", pred.columns.tolist())

print("Event rows:", len(events))
print("Event columns:", events.columns.tolist())

# Keep coordinates from persistent events
coords = events[
    ["event_id", "latitude", "longitude"]
].drop_duplicates("event_id")

# Remove old coordinates if they somehow exist
for col in ["latitude", "longitude"]:
    if col in pred.columns:
        pred = pred.drop(columns=[col])

# Merge
final = pred.merge(
    coords,
    on="event_id",
    how="left"
)

# Put important columns first
preferred = [
    "event_id",
    "latitude",
    "longitude",
    "risk_score",
    "risk_level"
]

existing_first = [
    c for c in preferred
    if c in final.columns
]

remaining = [
    c for c in final.columns
    if c not in existing_first
]

final = final[existing_first + remaining]

# Save
final.to_csv(
    pred_path,
    index=False
)

print("\nSaved:")
print(pred_path)

print("\nFinal columns:")
print(final.columns.tolist())

print("\nFinal data:")
print(final.to_string(index=False))

print("\nMissing coordinates:")
print(
    final[["latitude", "longitude"]]
    .isna()
    .sum()
)

print("\nDONE")
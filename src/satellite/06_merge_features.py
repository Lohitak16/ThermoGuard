import pandas as pd
from pathlib import Path

firms_path = "data/processed/thermal_events.csv"
s2_path = "data/processed/satellite_features.csv"
output_path = "data/processed/combined_features.csv"

firms = pd.read_csv(firms_path)
s2 = pd.read_csv(s2_path)

print("FIRMS events:", len(firms))
print("Sentinel-2 events:", len(s2))

merged = pd.merge(
    firms,
    s2,
    on="event_id",
    how="left",
    suffixes=("_firms", "_s2")
)

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(output_path, index=False)

print("\nCreated:")
print(output_path)

print("\nShape:", merged.shape)

print("\nColumns:")
for column in merged.columns:
    print(" -", column)

print("\nPreview:")
print(merged.head().to_string(index=False))
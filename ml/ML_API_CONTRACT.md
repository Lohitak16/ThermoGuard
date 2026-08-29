# ThermoGuard ML API Contract

## Purpose

The ThermoGuard ML module receives engineered thermal-event
features and returns an industrial likelihood and risk level.

The ML model is implemented using Random Forest.

---

## ML Input

The backend should provide these 9 numerical features:

| Feature | Type | Description |
|---|---|---|
| bright_ti4 | float | VIIRS brightness temperature |
| bright_ti5 | float | VIIRS background brightness temperature |
| thermal_difference | float | Difference between thermal channels |
| frp | float | Fire Radiative Power |
| confidence_score | float | Normalized detection confidence |
| hour | float/int | Acquisition hour |
| is_night | int | 0 = day, 1 = night |
| persistence_days | float/int | Number of days location persisted |
| detection_count | int | Number of detections |

---

## ML Output

The predictor returns:

```json
{
  "prediction": "Potential Industrial",
  "industrial_likelihood": 0.975,
  "risk_level": "HIGH"
}
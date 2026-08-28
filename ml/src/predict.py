import os
import joblib
import pandas as pd


# ============================================================
# ThermoGuard AI - Prediction Module
# ============================================================

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "thermoguard_baseline.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "feature_columns.txt"
)


# ------------------------------------------------------------
# Load trained model
# ------------------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at: {MODEL_PATH}"
    )

if not os.path.exists(FEATURE_PATH):
    raise FileNotFoundError(
        f"Feature list not found at: {FEATURE_PATH}"
    )


model = joblib.load(MODEL_PATH)


# ------------------------------------------------------------
# Load feature columns
# ------------------------------------------------------------

with open(FEATURE_PATH, "r", encoding="utf-8") as file:
    FEATURE_COLUMNS = [
        line.strip()
        for line in file
        if line.strip()
    ]


# ------------------------------------------------------------
# Prediction function
# ------------------------------------------------------------

def predict_industrial_risk(data):
    """
    Predict the likelihood that a thermal event
    is potentially industrial.

    Parameters
    ----------
    data : dict
        Dictionary containing the nine ML features.

    Returns
    -------
    dict
        Prediction label, industrial likelihood
        and risk level.
    """

    # --------------------------------------------------------
    # Convert input into DataFrame
    # --------------------------------------------------------

    input_df = pd.DataFrame([data])


    # --------------------------------------------------------
    # Check for missing features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )


    # --------------------------------------------------------
    # Keep exactly the same feature order used during training
    # --------------------------------------------------------

    input_df = input_df[FEATURE_COLUMNS]


    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    prediction = model.predict(input_df)[0]


    # --------------------------------------------------------
    # Generate model likelihood score
    # --------------------------------------------------------

    probabilities = model.predict_proba(input_df)[0]

    class_index = list(model.classes_).index(1)

    industrial_likelihood = probabilities[class_index]


    # --------------------------------------------------------
    # Convert prediction into human-readable label
    # --------------------------------------------------------

    if prediction == 1:
        prediction_label = "Potential Industrial"
    else:
        prediction_label = "Transient/Other"


    # --------------------------------------------------------
    # Determine risk level
    # --------------------------------------------------------

    if industrial_likelihood >= 0.75:

        risk_level = "HIGH"

    elif industrial_likelihood >= 0.40:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"


    # --------------------------------------------------------
    # Return backend-friendly result
    # --------------------------------------------------------

    return {
        "prediction": prediction_label,
        "industrial_likelihood": round(
            float(industrial_likelihood),
            4
        ),
        "risk_level": risk_level
    }


# ============================================================
# Local test
# ============================================================

if __name__ == "__main__":

    # Example thermal event
    # These values are only for testing the predictor.

    test_data = {

        "bright_ti4": 330.0,

        "bright_ti5": 292.0,

        "frp": 7.0,

        "thermal_difference": 38.0,

        "hour": 14,

        "is_night": 0,

        "confidence_score": 0.8,

        "persistence_days": 2,

        "detection_count": 3
    }


    # Run prediction

    result = predict_industrial_risk(test_data)


    # Display result

    print("ThermoGuard Prediction")
    print("----------------------")

    print(
        "Prediction:",
        result["prediction"]
    )

    print(
        "Industrial likelihood:",
        f"{result['industrial_likelihood']:.2%}"
    )

    print(
        "Risk level:",
        result["risk_level"]
    )
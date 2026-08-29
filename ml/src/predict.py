import os
import joblib
import pandas as pd


# ============================================================
# ThermoGuard AI - Production Prediction Module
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
# Required features
# ------------------------------------------------------------

REQUIRED_FEATURES = [
    "bright_ti4",
    "bright_ti5",
    "thermal_difference",
    "frp",
    "confidence_score",
    "hour",
    "is_night",
    "persistence_days",
    "detection_count"
]


# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not os.path.exists(FEATURE_PATH):
    raise FileNotFoundError(
        f"Feature list not found: {FEATURE_PATH}"
    )


model = joblib.load(MODEL_PATH)


# ------------------------------------------------------------
# Load feature order
# ------------------------------------------------------------

with open(
    FEATURE_PATH,
    "r",
    encoding="utf-8"
) as file:

    FEATURE_COLUMNS = [
        line.strip()
        for line in file
        if line.strip()
    ]


# ------------------------------------------------------------
# Verify feature configuration
# ------------------------------------------------------------

if FEATURE_COLUMNS != REQUIRED_FEATURES:

    raise ValueError(
        "Feature configuration mismatch.\n"
        f"Expected: {REQUIRED_FEATURES}\n"
        f"Found: {FEATURE_COLUMNS}"
    )


# ============================================================
# Validation
# ============================================================

def validate_input(data):
    """
    Validate input data before sending it to the ML model.
    """

    # --------------------------------------------------------
    # Check input type
    # --------------------------------------------------------

    if not isinstance(data, dict):

        raise ValueError(
            "Input must be a dictionary."
        )


    # --------------------------------------------------------
    # Check missing features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in data
    ]

    if missing_features:

        raise ValueError(
            f"Missing required features: "
            f"{missing_features}"
        )


    # --------------------------------------------------------
    # Check numeric values
    # --------------------------------------------------------

    for feature in FEATURE_COLUMNS:

        value = data[feature]

        if value is None:

            raise ValueError(
                f"Feature '{feature}' cannot be None."
            )

        try:

            numeric_value = float(value)

        except (TypeError, ValueError):

            raise ValueError(
                f"Feature '{feature}' must be numeric. "
                f"Received: {value}"
            )

        if pd.isna(numeric_value):

            raise ValueError(
                f"Feature '{feature}' cannot be NaN."
            )


# ============================================================
# Prediction function
# ============================================================

def predict_industrial_risk(data):
    """
    Generate a ThermoGuard industrial-risk prediction.

    Parameters
    ----------
    data : dict
        Dictionary containing the nine ML features.

    Returns
    -------
    dict
        Backend-friendly prediction response.
    """

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    validate_input(data)


    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    input_df = pd.DataFrame(
        [data]
    )


    # --------------------------------------------------------
    # Ensure correct feature order
    # --------------------------------------------------------

    input_df = input_df[
        FEATURE_COLUMNS
    ]


    # --------------------------------------------------------
    # Convert values to numeric
    # --------------------------------------------------------

    input_df = input_df.astype(float)


    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    prediction = model.predict(
        input_df
    )[0]


    # --------------------------------------------------------
    # Generate industrial likelihood
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        input_df
    )[0]


    # Find probability associated with class 1

    class_index = list(
        model.classes_
    ).index(1)

    industrial_likelihood = float(
        probabilities[class_index]
    )


    # --------------------------------------------------------
    # Human-readable prediction
    # --------------------------------------------------------

    if prediction == 1:

        prediction_label = (
            "Potential Industrial"
        )

    else:

        prediction_label = (
            "Transient/Other"
        )


    # --------------------------------------------------------
    # Risk classification
    # --------------------------------------------------------

    if industrial_likelihood >= 0.75:

        risk_level = "HIGH"

    elif industrial_likelihood >= 0.40:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"


    # --------------------------------------------------------
    # Backend-friendly response
    # --------------------------------------------------------

    return {
        "prediction": prediction_label,
        "industrial_likelihood": round(
            industrial_likelihood,
            4
        ),
        "risk_level": risk_level
    }


# ============================================================
# Local testing
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Example thermal event
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Run prediction
    # --------------------------------------------------------

    try:

        result = predict_industrial_risk(
            test_data
        )


        print(
            "ThermoGuard Prediction"
        )

        print(
            "----------------------"
        )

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


    except ValueError as error:

        print(
            "Input validation error:",
            error
        )
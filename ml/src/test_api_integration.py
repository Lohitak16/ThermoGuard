from predict import predict_industrial_risk


# ============================================================
# ThermoGuard ML -> Backend Integration Test
# ============================================================

def main():

    print("=" * 60)
    print("ThermoGuard ML API Integration Test")
    print("=" * 60)

    # --------------------------------------------------------
    # Example payload that FastAPI would receive
    # --------------------------------------------------------

    payload = {
        "bright_ti4": 330.0,
        "bright_ti5": 292.0,
        "thermal_difference": 38.0,
        "frp": 7.0,
        "confidence_score": 0.8,
        "hour": 14,
        "is_night": 0,
        "persistence_days": 2,
        "detection_count": 3
    }

    print("\nInput payload:")
    print(payload)

    # --------------------------------------------------------
    # Call ML prediction
    # --------------------------------------------------------

    try:

        result = predict_industrial_risk(payload)

    except ValueError as error:

        print("\nValidation error:")
        print(error)
        return

    except Exception as error:

        print("\nUnexpected ML error:")
        print(error)
        return

    # --------------------------------------------------------
    # Display response
    # --------------------------------------------------------

    print("\nML response:")
    print(result)

    # --------------------------------------------------------
    # Verify response structure
    # --------------------------------------------------------

    required_outputs = [
        "prediction",
        "industrial_likelihood",
        "risk_level"
    ]

    missing_outputs = [
        key
        for key in required_outputs
        if key not in result
    ]

    if missing_outputs:

        print(
            "\n❌ Integration test failed."
        )

        print(
            "Missing outputs:",
            missing_outputs
        )

        return

    # --------------------------------------------------------
    # Validate likelihood
    # --------------------------------------------------------

    probability = result[
        "industrial_likelihood"
    ]

    if not 0.0 <= probability <= 1.0:

        print(
            "\n❌ Integration test failed."
        )

        print(
            "Industrial likelihood must be "
            "between 0 and 1."
        )

        return

    # --------------------------------------------------------
    # Validate risk level
    # --------------------------------------------------------

    valid_risk_levels = [
        "LOW",
        "MEDIUM",
        "HIGH"
    ]

    if result["risk_level"] not in valid_risk_levels:

        print(
            "\n❌ Integration test failed."
        )

        print(
            "Invalid risk level:",
            result["risk_level"]
        )

        return

    # --------------------------------------------------------
    # Success
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("✅ ML INTEGRATION TEST PASSED")
    print("=" * 60)

    print(
        "\nPrediction:",
        result["prediction"]
    )

    print(
        "Industrial likelihood:",
        f"{probability:.2%}"
    )

    print(
        "Risk level:",
        result["risk_level"]
    )


if __name__ == "__main__":
    main()
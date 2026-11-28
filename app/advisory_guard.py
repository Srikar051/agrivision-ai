
"""Conservative advisory checks for AgriVision AI.

This is a prototype decision policy, not a calibrated
out-of-distribution detector or validated safety system.
"""

SUPPORTED_CLASSES = {
    "Potato_Early_Blight",
    "Potato_Healthy",
    "Potato_Late_Blight",
    "Tomato_Early_Blight",
    "Tomato_Healthy",
    "Tomato_Late_Blight",
}


def assess_prediction(results):
    """
    Accept top-3 prediction dictionaries:
        [{"class_name": str, "score": float}, ...]

    Return a decision dictionary without modifying results.
    """
    if not results:
        return {
            "status": "review_required",
            "reason": "No prediction available.",
            "allow_specific_advice": False,
        }

    try:
        top = results[0]
        class_name = top["class_name"]
        confidence = float(top["score"])
    except (KeyError, TypeError, ValueError, IndexError):
        return {
            "status": "review_required",
            "reason": "Invalid prediction format.",
            "allow_specific_advice": False,
        }

    if class_name not in SUPPORTED_CLASSES:
        return {
            "status": "review_required",
            "reason": "Unsupported prediction class.",
            "allow_specific_advice": False,
        }

    if not 0.0 <= confidence <= 1.0:
        return {
            "status": "review_required",
            "reason": "Invalid confidence score.",
            "allow_specific_advice": False,
        }

    # Prototype policy only: thresholds are not calibrated.
    if confidence < 0.80:
        return {
            "status": "review_required",
            "reason": "Prediction confidence is below the provisional threshold.",
            "allow_specific_advice": False,
        }

    if len(results) > 1:
        try:
            second = results[1]
            second_class = second["class_name"]
            second_score = float(second["score"])
        except (KeyError, TypeError, ValueError):
            return {
                "status": "review_required",
                "reason": "Invalid second prediction.",
                "allow_specific_advice": False,
            }

        if (
            second_class not in SUPPORTED_CLASSES
            or not 0.0 <= second_score <= 1.0
            or second_score > confidence
        ):
            return {
                "status": "review_required",
                "reason": "Inconsistent prediction ranking.",
                "allow_specific_advice": False,
            }

        if confidence - second_score < 0.15:
            return {
                "status": "review_required",
                "reason": "Top predictions are too close.",
                "allow_specific_advice": False,
            }

    return {
        "status": "provisional_supported",
        "reason": (
            "Prediction passed provisional confidence checks. "
            "This does not establish that the image is in-distribution."
        ),
        "allow_specific_advice": True,
    }

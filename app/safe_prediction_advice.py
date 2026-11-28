"""Fail-closed farmer-facing prediction notice.

No agricultural treatment recommendations are authorized here.
"""


def build_safe_prediction_advice(language, class_name, score):
    """Return a fixed notice independent of model confidence."""

    return {
        "title": "Agricultural review required",
        "items": [
            (
                "This image result is preliminary and has not "
                "been independently verified."
            ),
            (
                "Do not make pesticide, fertilizer, or other crop "
                "treatment decisions based only on this prediction."
            ),
            (
                "Consult a qualified local agricultural expert "
                "before taking treatment action."
            ),
        ],
        "status": "review_required",
        "advisory_authorized": False,
        "language": "en",
    }


"""AgriVision AI: offline advisory knowledge foundation.

No network calls. No LLM dependency.
Agricultural source verification remains pending.
"""

from app.advisory_guard import (
    SUPPORTED_CLASSES,
    assess_prediction,
)


DISEASE_INFORMATION = {
    "Early_Blight": {
        "display_name": "Early blight",
        "category": "disease",
        "urgency": "routine_review",
        "summary": (
            "The image classifier suggests possible early blight. "
            "A photograph alone cannot confirm the diagnosis."
        ),
    },
    "Late_Blight": {
        "display_name": "Late blight",
        "category": "disease",
        "urgency": "prompt_review",
        "summary": (
            "The image classifier suggests possible late blight. "
            "Prompt local expert confirmation is recommended."
        ),
    },
    "Healthy": {
        "display_name": "Apparently healthy",
        "category": "observation",
        "urgency": "routine_monitoring",
        "summary": (
            "The image appears consistent with the healthy class. "
            "This does not rule out disease or pest infestation."
        ),
    },
}


def get_knowledge_record(class_name):
    """Return a new dictionary for a supported class."""

    if class_name not in SUPPORTED_CLASSES:
        return None

    crop, condition = class_name.split("_", 1)
    information = DISEASE_INFORMATION[condition]

    return {
        "class_name": class_name,
        "crop": crop.lower(),
        "condition": information["display_name"],
        "category": information["category"],
        "urgency": information["urgency"],
        "summary": information["summary"],
        "source_status": "verification_pending",
        "source_references": [],
        "region": None,
        "validated_treatment": False,
    }


def build_advisory_context(predictions):
    """Prepare conservative, structured context for a future LLM."""

    decision = assess_prediction(predictions)

    if not decision["allow_specific_advice"]:
        return {
            "status": "review_required",
            "reason": decision["reason"],
            "knowledge": None,
            "llm_allowed": False,
        }

    record = get_knowledge_record(
        predictions[0]["class_name"]
    )

    if record is None:
        return {
            "status": "review_required",
            "reason": "No supported knowledge record.",
            "knowledge": None,
            "llm_allowed": False,
        }

    return {
        "status": "provisional_supported",
        "reason": decision["reason"],
        "knowledge": record,
        "llm_allowed": False,
    }

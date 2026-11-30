"""Fail-closed presentation of experimental severity.

The current colour heuristic is not biologically validated.
"""


def build_safe_severity_view(experimental_result):
    """Retain previews but suppress unvalidated numeric severity."""

    if not isinstance(experimental_result, dict):
        return {
            "available": False,
            "label": "Not assessed",
            "percent": None,
            "message": "Validated disease severity is unavailable.",
            "method": "Experimental visual analysis",
            "mask_image": None,
            "overlay_image": None,
            "damage_mask_image": None,
            "damage_overlay_image": None,
        }

    return {
        "available": False,
        "label": "Not assessed",
        "percent": None,
        "message": (
            "Validated disease severity is unavailable. "
            "Experimental image analysis does not establish "
            "the extent or cause of crop disease."
        ),
        "method": "Experimental visual analysis",
        "mask_image": None,
        "overlay_image": None,
        "damage_mask_image": None,
        "damage_overlay_image": None,
    }

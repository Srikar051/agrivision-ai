"""Read-only experimental classifier/evidence assessment."""

import json
import os
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(
    prefix="/internal/evidence",
    tags=["internal-evidence"],
)

LEGACY_METADATA = (
    Path.home()
    / "agrivision-multicrop-data"
    / "deployment"
    / "efficientnet_b0_38class_onnx_v1"
    / "metadata.json"
)

FIELD_CANDIDATE_METADATA = Path(__file__).resolve().parents[1] / "models/field_candidate_v1/metadata.json"
DEFAULT_METADATA = (
    FIELD_CANDIDATE_METADATA
    if os.getenv("AGRIVISION_USE_FIELD_CANDIDATE") == "1" else LEGACY_METADATA
)


class AssessmentRequest(BaseModel):
    class_name: str = Field(min_length=1, max_length=200)
    score: float = Field(ge=0.0, le=1.0)
    region: str = Field(min_length=1, max_length=100)


def get_labels(metadata):
    output = metadata.get("output", {})
    if isinstance(output, dict):
        labels = output.get("class_names")
        if (
            isinstance(labels, list)
            and len(labels) == 38
            and all(isinstance(x, str) and x.strip() for x in labels)
            and len(set(labels)) == len(labels)
        ):
            return labels

    for key in ("class_names", "classes", "labels", "class_labels"):
        labels = metadata.get(key)
        if isinstance(labels, list):
            return labels

    for key in ("idx_to_class", "index_to_class"):
        mapping = metadata.get(key)
        if isinstance(mapping, dict):
            return [
                value for _, value in sorted(
                    mapping.items(),
                    key=lambda item: int(item[0]),
                )
            ]

    raise ValueError("Classifier labels unavailable")


@router.post("/assess")
def assess(payload: AssessmentRequest):
    metadata_path = Path(
        os.getenv(
            "AGRIVISION_MULTICROP_METADATA",
            str(DEFAULT_METADATA),
        )
    )

    try:
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        labels = get_labels(metadata)
        recognized = payload.class_name in labels
    except (OSError, ValueError, TypeError, KeyError):
        recognized = False

    return {
        "status": "review_required",
        "class_name": payload.class_name,
        "class_recognized": recognized,
        "score": payload.score,
        "region": payload.region,
        "evidence_authenticated": False,
        "llama_generation_allowed": False,
        "farmer_advisory_authorized": False,
        "reason": (
            "Classifier recognition does not establish "
            "agricultural evidence authenticity or approval."
        ),
    }

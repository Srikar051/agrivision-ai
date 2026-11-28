"""Experimental offline pipeline coordinator.

Does not authorize farmer advice or trust client-supplied evidence.
"""

import os

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from integration.evidence_assessment_router_v1 import (
    DEFAULT_METADATA,
    get_labels,
)
from integration.regional_coverage_router_v1 import (
    CoverageRequest,
    coverage,
)
from integration.llama_generation_router_v1 import (
    GenerationRequest,
    generate,
)

import json
from pathlib import Path

router = APIRouter(
    prefix="/internal/offline",
    tags=["internal-offline"],
)


class PipelineRequest(BaseModel):
    class_name: str = Field(min_length=1, max_length=200)
    confidence: float = Field(ge=0.0, le=1.0)
    region: str = Field(default="Telangana", min_length=1, max_length=100)
    generate_draft: bool = False


@router.post("/pipeline")
def run_pipeline(payload: PipelineRequest, request: Request):
    if request.client is None or request.client.host not in (
        "127.0.0.1", "::1", "testclient"
    ):
        raise HTTPException(403, "Internal endpoint only")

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
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Classifier metadata unavailable")

    if payload.class_name not in labels:
        raise HTTPException(422, "Unknown classifier class")

    evidence = coverage(
        CoverageRequest(
            region=payload.region,
            class_name=payload.class_name,
        ),
        request,
    )

    if (
        evidence.get("evidence_authenticated") is not False
        or evidence.get("llama_generation_allowed") is not False
        or evidence.get("farmer_advisory_authorized") is not False
    ):
        raise HTTPException(503, "Unsafe evidence response")

    from integration.grounded_guidance_v1 import build_guidance
    from integration.grounded_reasoning_v1 import order_actions

    guidance = build_guidance(payload.class_name, payload.region)
    draft = None
    draft_status = "not_requested"
    reasoning = {"status": "not_requested", "runtime": None}

    if payload.generate_draft:
        if os.getenv("AGRIVISION_ENABLE_INTERNAL_LLAMA") != "1":
            reasoning = {"status": "llama_disabled", "runtime": None}
        else:
            reasoning = order_actions(
                guidance, generate, request, GenerationRequest
            )
        draft_status = reasoning["status"]

    guidance["reasoning"] = reasoning

    return {
        "status": "experimental_pipeline",
        "class_name": payload.class_name,
        "confidence": payload.confidence,
        "region": payload.region,
        "evidence": evidence,
        "draft_status": draft_status,
        "draft_for_review": draft,
        "draft_scope": "unverified_observation_explanation_only",
        "grounded_guidance": guidance,
        "review_message": (
            draft if draft is not None else
            "The image-model result has not been verified. "
            "Please provide a sharp close-up of the affected leaf "
            "and a photo of the whole plant for review."
        ),
        "review_message_source": (
            "experimental_llama_draft" if draft is not None
            else "fixed_review_notice"
        ),
        "prediction_provenance": "caller_supplied_unverified",
        "evidence_authenticated": False,
        "farmer_advisory_authorized": False,
    }

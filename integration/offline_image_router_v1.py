"""Experimental image-to-evidence pipeline. No farmer advice authorization."""

import math

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from integration.offline_advisory_context_v1 import issue_followup_context
from integration.onnx_multicrop_router_v1 import predict_multicrop
from integration.offline_pipeline_router_v1 import PipelineRequest, run_pipeline

router = APIRouter(prefix="/internal/offline", tags=["internal-offline"])


class PredictionExtractionError(ValueError):
    pass


def extract_top_prediction(result):
    """Accept known prediction shapes; fail closed on unknown structures."""
    if not isinstance(result, dict):
        raise PredictionExtractionError("Model result is not a JSON object")

    candidates = None

    for key in ("predictions", "top_predictions", "top_k"):
        value = result.get(key)
        if isinstance(value, list) and value:
            candidates = value
            break

    if candidates is None:
        raise PredictionExtractionError(
            "Unknown prediction format; inspect ONNX result schema"
        )

    first = candidates[0]

    if not isinstance(first, dict):
        raise PredictionExtractionError("Invalid prediction entry")

    label = next(
        (
            first[key]
            for key in ("class_name", "class_label", "label", "class")
            if isinstance(first.get(key), str)
        ),
        None,
    )

    confidence = next(
        (
            first[key]
            for key in ("confidence", "probability", "score")
            if type(first.get(key)) in (float, int)
        ),
        None,
    )

    if not label or confidence is None:
        raise PredictionExtractionError("Missing label or confidence")

    confidence = float(confidence)

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise PredictionExtractionError(
            "Confidence must be a probability between 0 and 1"
        )

    return label, confidence


@router.post("/analyze-image")
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    region: str = Form(default="Telangana", min_length=1, max_length=100),
    reviewed_condition: str = Form(default="", max_length=180),
    crop_hint: str = Form(default="", max_length=50),
    generate_draft: bool = Form(default=False),
):
    if request.client is None or request.client.host not in (
        "127.0.0.1", "::1", "testclient"
    ):
        raise HTTPException(403, "Internal endpoint only")

    from starlette.concurrency import run_in_threadpool

    from integration.lesion_overlay_v1 import MAX_UPLOAD_BYTES, build_lesion_overlay

    overlay_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.seek(0)
    prediction = (
        await predict_multicrop(file, crop_hint=crop_hint)
        if crop_hint.strip() else await predict_multicrop(file)
    )

    try:
        label, confidence = extract_top_prediction(prediction)
    except PredictionExtractionError as exc:
        raise HTTPException(
            503,
            f"Prediction integration unavailable: {exc}",
        ) from exc

    review_matches = reviewed_condition.strip() == label
    pipeline = run_pipeline(
        PipelineRequest(
            class_name=label,
            confidence=confidence,
            region=region,
            generate_draft=generate_draft and review_matches,
        ),
        request,
    )

    if not review_matches:
        pipeline["grounded_guidance"].update(
            status="review_required",
            record=None,
        )
    elif pipeline["grounded_guidance"]["record"]:
        pipeline["grounded_guidance"]["followup_context"] = issue_followup_context(label, region)

    return {
        "status": "experimental_image_analysis",
        "model": "EfficientNet-B0 ONNX 38-class",
        "prediction": prediction,
        "pipeline": pipeline,
        "lesion_overlay": await run_in_threadpool(build_lesion_overlay, overlay_bytes),
        "prediction_provenance": "server_inference",
        "field_validated": False,
        "farmer_advisory_authorized": False,
    }


# AGRIVISION_OFFLINE_REVIEW_PAGE_V1
from pathlib import Path
from fastapi.responses import HTMLResponse

@router.get("/review", response_class=HTMLResponse)
def offline_review_page():
    path = Path(__file__).resolve().parents[1] / "templates/offline_review.html"
    return HTMLResponse(path.read_text(encoding="utf-8"))


# AGRIVISION_MULTILINGUAL_REVIEW_V1
from integration.multilingual_review_v1 import router as multilingual_review_router
router.include_router(multilingual_review_router)


# AGRIVISION_GROUNDED_AUDIO_V1
from integration.grounded_audio_v1 import router as grounded_audio_router
router.include_router(grounded_audio_router)
 
from integration.offline_followup_v1 import router as offline_followup_router

router.include_router(offline_followup_router)

from integration.offline_advice_voice_v1 import router as advice_voice_router

router.include_router(advice_voice_router)

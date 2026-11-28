"""Experimental numeric-ID pest detection endpoint."""

import io
import logging
import os
from functools import lru_cache
from pathlib import Path

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from integration.grounded_guidance_v1 import build_pest_guidance
from integration.offline_advisory_context_v1 import issue_followup_context
from integration.grounded_reasoning_v1 import order_actions
from integration.llama_generation_router_v1 import GenerationRequest, generate

router = APIRouter(prefix="/experimental/pests", tags=["experimental-pests"])
logger = logging.getLogger(__name__)

MAX_BYTES = 8 * 1024 * 1024
TYPES = {"image/jpeg", "image/png", "image/webp"}
FORMATS = {"JPEG", "PNG", "WEBP"}


@lru_cache(maxsize=1)
def get_runtime():
    # Lazy import: loading the app does not initialize ONNX Runtime.
    from integration.pest_onnx_runtime_v1 import PestONNXRuntime

    default = (
        Path(__file__).resolve().parents[1]
        / "pest_detection/exports/ip102_fp32_640/ip102_baseline.onnx"
    )
    model_path = Path(os.environ.get("AGRIVISION_PEST_ONNX", str(default)))
    return PestONNXRuntime(model_path)


def analyze_bytes(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if image.format not in FORMATS:
                raise HTTPException(415, "Unsupported image format")
            if not (
                0 < width <= 6000 and 0 < height <= 6000
                and width * height <= 20_000_000
            ):
                raise HTTPException(413, "Image dimensions exceed limits")
            image.verify()

        with Image.open(io.BytesIO(data)) as image:
            image.load()
            decoded = image.copy()

    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Image dimensions exceed limits")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(400, "Invalid image")

    try:
        result = get_runtime().predict(decoded)
    except Exception:
        logger.exception("Experimental pest inference failed")
        raise HTTPException(503, "Experimental pest model unavailable")
    finally:
        decoded.close()

    result["prediction_provenance"] = "server_onnx_cpu_inference"
    return result


@router.post("/predict")
async def predict_pests(
    request: Request,
    file: UploadFile = File(...),
    region: Annotated[str, Form(min_length=1, max_length=100)] = "India",
    crop: Annotated[str, Form(max_length=80)] = "",
    generate_draft: Annotated[bool, Form()] = False,
):
    try:
        if file.content_type not in TYPES:
            raise HTTPException(415, "Unsupported image type")
        data = await file.read(MAX_BYTES + 1)
        if not data:
            raise HTTPException(400, "Empty upload")
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Upload exceeds 8 MiB")
        result = await run_in_threadpool(analyze_bytes, data)
        detections = [] if os.environ.get("AGRIVISION_PEST_ONNX") else result["detections"]
        guidance = build_pest_guidance(detections, crop, region)
        if generate_draft and guidance["record"]:
            guidance["reasoning"] = await run_in_threadpool(
                order_actions, guidance, generate, request, GenerationRequest
            )
        if guidance["record"]:
            guidance["followup_context"] = issue_followup_context(guidance["class_name"], region)
        result["grounded_guidance"] = guidance
        return result
    finally:
        await file.close()


# AGRIVISION_PEST_PAGE_V1
from fastapi.responses import HTMLResponse

@router.get("/", response_class=HTMLResponse)
def pest_page():
    page = (
        Path(__file__).resolve().parents[1]
        / "templates/pests_experimental.html"
    )
    return HTMLResponse(page.read_text(encoding="utf-8"))

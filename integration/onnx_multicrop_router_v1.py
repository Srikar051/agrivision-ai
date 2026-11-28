"""Optional 38-class ONNX integration for the original AgriVision app."""

import io
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

RUNTIME_DIR = Path.home() / "agrivision-multicrop-data" / "deployment"

router = APIRouter(prefix="/experimental/multicrop", tags=["multicrop"])

MAX_BYTES = 8 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@lru_cache(maxsize=1)
def get_predictor():
    import os

    if os.environ.get("AGRIVISION_USE_FIELD_CANDIDATE") == "1":
        from integration.field_candidate_runtime_v1 import FieldCandidatePredictor

        return FieldCandidatePredictor()
    # Load the legacy helper only when the legacy model is selected.
    if str(RUNTIME_DIR) not in sys.path:
        sys.path.insert(0, str(RUNTIME_DIR))
    from portable_onnx_runtime_v1 import PortableONNXPredictor

    return PortableONNXPredictor()


@router.post("/predict")
async def predict_multicrop(
    file: UploadFile = File(...),
    crop_hint: str = "",
):
    crop_hint = crop_hint.strip().casefold()
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type")

    data = await file.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Invalid image size")

    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Unsupported image format")
            image.verify()
    except (UnidentifiedImageError, ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image")

    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "leaf.png"
        image_path.write_bytes(data)

        try:
            predictor = get_predictor()
            if crop_hint:
                if crop_hint not in getattr(predictor, "available_crops", ()):
                    raise HTTPException(
                        status_code=422, detail="Crop hint unavailable for this model or crop."
                    )
                result = predictor.predict(image_path, top_k=3, crop_hint=crop_hint)
            else:
                result = predictor.predict(image_path, top_k=3)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Experimental model unavailable",
            ) from exc

    return result


@router.get("/", response_class=HTMLResponse)
async def multicrop_page():
    return """
    <html>
      <head><title>AgriVision AI Multicrop</title></head>
      <body>
        <h2>AgriVision AI — Experimental 38-Class Analysis</h2>
        <p>Return to <a href="/">the original AgriVision application</a>.</p>
        <p>Experimental model. Not field validated.</p>
        <p>Use the API endpoint /experimental/multicrop/predict.</p>
      </body>
    </html>
    """

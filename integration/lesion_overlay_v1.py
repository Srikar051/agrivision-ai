"""Experimental PlantSeg lesion overlays for the offline review page."""

import base64
import io
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MODEL_SIZE = 320
PREVIEW_SIZE = 960
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / (
    "models/plantseg_lesions_healthy_negative_v1.onnx"
)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        path, sess_options=options, providers=["CPUExecutionProvider"]
    )


def build_lesion_overlay(image_bytes):
    model_path = Path(os.environ.get("AGRIVISION_LESION_ONNX_PATH", str(DEFAULT_MODEL)))
    if not image_bytes or len(image_bytes) > MAX_UPLOAD_BYTES or not model_path.is_file():
        return {"status": "unavailable"}

    try:
        with Image.open(io.BytesIO(image_bytes)) as upload:
            image = ImageOps.exif_transpose(upload).convert("RGB")

        scaled = image.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
        rgb = np.asarray(scaled, dtype=np.float32)
        inputs = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None] / np.float32(255))
        logits = _session(str(model_path)).run(
            ["lesion_logits"], {"image_rgb_01": inputs}
        )[0]
        if logits.shape != (1, 1, MODEL_SIZE, MODEL_SIZE) or not np.isfinite(logits).all():
            raise ValueError("Unexpected lesion model output")

        image.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS)
        scaled_logits = Image.fromarray(logits[0, 0]).resize(
            image.size, Image.Resampling.BILINEAR
        )
        mask = np.asarray(scaled_logits) >= 0
        if not mask.any():
            return {"status": "no_regions_predicted"}

        tint = Image.new("RGBA", image.size, (255, 65, 35))
        tint.putalpha(Image.fromarray(mask.astype(np.uint8) * 112))
        preview = Image.alpha_composite(image.convert("RGBA"), tint).convert("RGB")
        buffer = io.BytesIO()
        preview.save(buffer, "JPEG", quality=85)
        return {
            "status": "experimental_overlay",
            "mime_type": "image/jpeg",
            "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
    except Exception:
        logger.exception("Experimental lesion overlay failed")
        return {"status": "unavailable"}

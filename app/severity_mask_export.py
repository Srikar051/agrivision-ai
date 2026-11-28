"""Export experimental estimator masks for evaluation.

Exports are NOT reference annotations or validated disease masks.
"""

import base64
import binascii
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from app.severity import estimate_visible_severity


def decode_mask(encoded):
    """Decode a binary grayscale PNG from the existing estimator."""

    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Missing encoded mask")

    if len(encoded) > 8_000_000:
        raise ValueError("Encoded mask exceeds size limit")

    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid base64 mask") from exc

    if len(raw) > 6_000_000:
        raise ValueError("Decoded mask exceeds size limit")

    with Image.open(BytesIO(raw)) as image:
        if image.format != "PNG" or image.mode not in ("1", "L"):
            raise ValueError("Expected binary grayscale PNG")

        if image.width > 4096 or image.height > 4096:
            raise ValueError("Mask dimensions exceed limit")

        array = np.array(image.convert("L"), dtype=np.uint8)

    if array.ndim != 2 or array.size == 0:
        raise ValueError("Invalid mask dimensions")

    if not np.all((array == 0) | (array == 255)):
        raise ValueError("Mask must contain only 0 and 255")

    return array


def export_predicted_masks(image, class_name, folder):
    """Write predicted masks without altering reference annotations."""

    folder = Path(folder)

    if folder.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing folder: {folder}"
        )

    result = estimate_visible_severity(
        image.copy(), class_name
    )

    if not result.get("available"):
        raise ValueError(
            "Estimator did not produce available masks"
        )

    leaf = decode_mask(result.get("mask_image"))
    lesion = decode_mask(result.get("damage_mask_image"))

    if leaf.shape != lesion.shape:
        raise ValueError("Predicted mask dimensions differ")

    if not np.any(leaf):
        raise ValueError("Predicted leaf mask is empty")

    if np.any((lesion == 255) & (leaf == 0)):
        raise ValueError("Predicted lesion lies outside leaf mask")

    # Both masks are validated before creating output files.
    folder.mkdir(parents=True, exist_ok=False)

    try:
        Image.fromarray(leaf).save(
            folder / "predicted_leaf.png"
        )
        Image.fromarray(lesion).save(
            folder / "predicted_lesion.png"
        )
    except Exception:
        for name in (
            "predicted_leaf.png",
            "predicted_lesion.png",
        ):
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()
        raise

    return {
        "folder": str(folder),
        "shape": list(leaf.shape),
        "experimental": True,
        "validated": False,
        "method": result.get("method"),
    }

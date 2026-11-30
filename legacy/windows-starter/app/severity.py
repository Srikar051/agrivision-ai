
"""
AgriVision AI — Experimental Leaf Segmentation and Damage Estimator

Creates:
1. Binary leaf segmentation mask.
2. Green leaf segmentation overlay.
3. Potential abnormal-colour mask.
4. Red overlay highlighting potentially abnormal-colour regions.
5. Experimental visible-discoloration estimate.

This is a prototype, not a validated plant disease severity tool.
"""

import base64
from io import BytesIO

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None


HEALTHY_CLASSES = {"Potato_Healthy", "Tomato_Healthy"}


def _encode_png(array):
    """Encode a NumPy array as a Base64 PNG string."""
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _empty_result(message):
    return {
        "available": False,
        "label": "Not assessed",
        "percent": None,
        "message": message,
        "method": "Experimental segmentation and colour analysis",
        "mask_image": None,
        "overlay_image": None,
        "damage_mask_image": None,
        "damage_overlay_image": None,
    }


def _rgb_to_hsv(rgb):
    """Convert RGB float values in [0, 1] into hue, saturation and value."""
    maximum = np.max(rgb, axis=2)
    minimum = np.min(rgb, axis=2)
    delta = maximum - minimum

    hue = np.zeros_like(maximum)
    saturation = np.zeros_like(maximum)
    value = maximum.copy()

    nonzero = maximum > 1e-6
    saturation[nonzero] = delta[nonzero] / maximum[nonzero]

    valid = delta > 1e-6
    red = valid & (rgb[:, :, 0] == maximum)
    green = valid & (rgb[:, :, 1] == maximum)
    blue = valid & (rgb[:, :, 2] == maximum)

    hue[red] = (
        60 * (
            (rgb[:, :, 1][red] - rgb[:, :, 2][red])
            / delta[red] % 6
        )
    )
    hue[green] = (
        60 * (
            (rgb[:, :, 2][green] - rgb[:, :, 0][green])
            / delta[green] + 2
        )
    )
    hue[blue] = (
        60 * (
            (rgb[:, :, 0][blue] - rgb[:, :, 1][blue])
            / delta[blue] + 4
        )
    )

    hue %= 360
    return hue, saturation, value


def _grabcut_leaf_mask(rgb_uint8):
    """Attempt foreground segmentation using OpenCV GrabCut."""
    if cv2 is None:
        return None

    height, width = rgb_uint8.shape[:2]
    if height < 30 or width < 30:
        return None

    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    mask = np.zeros((height, width), dtype=np.uint8)

    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)

    margin_x = max(1, int(width * 0.03))
    margin_y = max(1, int(height * 0.03))

    rectangle = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y),
    )

    try:
        cv2.grabCut(
            bgr,
            mask,
            rectangle,
            background_model,
            foreground_model,
            5,
            cv2.GC_INIT_WITH_RECT,
        )

        foreground = (
            (mask == cv2.GC_FGD)
            | (mask == cv2.GC_PR_FGD)
        )

        fraction = float(np.mean(foreground))
        if fraction < 0.05 or fraction > 0.98:
            return None

        binary = foreground.astype(np.uint8)
        kernel = np.ones((5, 5), dtype=np.uint8)

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )
        return binary.astype(bool)

    except Exception:
        return None


def _fallback_leaf_mask(rgb):
    """Approximate foreground segmentation using vegetation colours."""
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]

    hue, saturation, value = _rgb_to_hsv(rgb)

    green_pixels = (
        (green > red * 0.90)
        & (green > blue * 0.85)
        & (green > 0.12)
        & (hue >= 25)
        & (hue <= 165)
        & (saturation > 0.12)
        & (value > 0.08)
    )

    if not np.any(green_pixels):
        height, width = value.shape
        central = np.zeros_like(value, dtype=bool)
        central[
            int(height * 0.08):int(height * 0.92),
            int(width * 0.08):int(width * 0.92),
        ] = True

        return (
            central
            & (saturation > 0.18)
            & (value > 0.12)
        )

    if cv2 is not None:
        binary = green_pixels.astype(np.uint8)
        kernel = np.ones((9, 9), dtype=np.uint8)
        expanded = cv2.dilate(
            binary,
            kernel,
            iterations=2,
        ).astype(bool)

        abnormal_colour = (
            (hue <= 55)
            & (saturation > 0.20)
            & (value > 0.12)
        )
        return expanded & (green_pixels | abnormal_colour)

    expanded = green_pixels.copy()
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            expanded |= np.roll(
                np.roll(green_pixels, dy, axis=0),
                dx,
                axis=1,
            )

    abnormal_colour = (
        (hue <= 55)
        & (saturation > 0.20)
        & (value > 0.12)
    )
    return expanded & (green_pixels | abnormal_colour)


def _make_leaf_overlay(rgb_uint8, leaf_mask):
    """Create a green foreground overlay with an optional yellow outline."""
    original = rgb_uint8.astype(np.float32)
    overlay = original.copy()

    green = np.array([30, 220, 100], dtype=np.float32)
    alpha = 0.38

    overlay[leaf_mask] = (
        original[leaf_mask] * (1 - alpha)
        + green * alpha
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    if cv2 is not None:
        binary = leaf_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        overlay_bgr = cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR,
        )
        cv2.drawContours(
            overlay_bgr,
            contours,
            -1,
            (0, 255, 255),
            2,
        )
        overlay = cv2.cvtColor(
            overlay_bgr,
            cv2.COLOR_BGR2RGB,
        )

    return overlay


def _find_potentially_abnormal_colours(rgb, leaf_mask):
    """
    Flag candidate yellow/brown, reddish and dark pixels inside the leaf mask.

    These rules are experimental and may also flag normal leaf features,
    shadows, veins or lighting artefacts.
    """
    hue, saturation, value = _rgb_to_hsv(rgb)

    yellow_brown = (
        (hue >= 12)
        & (hue <= 55)
        & (saturation > 0.18)
        & (value > 0.15)
    )

    reddish = (
        ((hue <= 12) | (hue >= 345))
        & (saturation > 0.20)
        & (value < 0.90)
    )

    dark_regions = (
        (value < 0.22)
        & (saturation > 0.18)
    )

    candidates = (
        (yellow_brown | reddish | dark_regions)
        & leaf_mask
    )

    # Remove isolated speckles and very small colour patches when OpenCV
    # is available. This is a visual cleanup, not biological validation.
    if cv2 is not None:
        candidate_uint8 = candidates.astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)

        candidate_uint8 = cv2.morphologyEx(
            candidate_uint8,
            cv2.MORPH_OPEN,
            kernel,
        )
        candidates = candidate_uint8.astype(bool) & leaf_mask

    return candidates


def _make_damage_overlay(rgb_uint8, damage_mask):
    """Highlight candidate abnormal-colour regions in red."""
    original = rgb_uint8.astype(np.float32)
    overlay = original.copy()

    red = np.array([255, 35, 35], dtype=np.float32)
    alpha = 0.58

    overlay[damage_mask] = (
        original[damage_mask] * (1 - alpha)
        + red * alpha
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Add a fine outline around candidate regions where OpenCV is available.
    if cv2 is not None and np.any(damage_mask):
        binary = damage_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        overlay_bgr = cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR,
        )
        cv2.drawContours(
            overlay_bgr,
            contours,
            -1,
            (0, 0, 255),
            1,
        )
        overlay = cv2.cvtColor(
            overlay_bgr,
            cv2.COLOR_BGR2RGB,
        )

    return overlay


def estimate_visible_severity(
    image: Image.Image,
    class_name: str,
) -> dict:
    """
    Return leaf segmentation, candidate-colour overlay and experimental
    discoloration estimate.

    The percentage is the fraction of segmented foreground pixels flagged
    by the colour heuristic. It is not a validated severity score.
    """
    if class_name in HEALTHY_CLASSES:
        return _empty_result(
            "The model predicted a healthy class. "
            "No visible-damage estimate is assigned."
        )

    try:
        image = image.convert("RGB")
        image.thumbnail((512, 512))
        rgb_uint8 = np.asarray(image, dtype=np.uint8)

        if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
            return _empty_result("The image could not be processed.")

        height, width = rgb_uint8.shape[:2]
        if height < 30 or width < 30:
            return _empty_result(
                "The image is too small for segmentation. "
                "Upload a larger, clearer leaf image."
            )

        leaf_mask = _grabcut_leaf_mask(rgb_uint8)

        if leaf_mask is not None:
            method = "OpenCV GrabCut"
        else:
            rgb = rgb_uint8.astype(np.float32) / 255.0
            leaf_mask = _fallback_leaf_mask(rgb)
            method = "Experimental colour-based segmentation"

        total_leaf_pixels = int(np.count_nonzero(leaf_mask))
        minimum_pixels = max(100, int(height * width * 0.01))

        if total_leaf_pixels < minimum_pixels:
            return _empty_result(
                "A sufficiently clear leaf region could not be isolated. "
                "Try a sharp image with one leaf and a contrasting background."
            )

        rgb = rgb_uint8.astype(np.float32) / 255.0

        # 1. Binary leaf mask: white = selected foreground.
        mask_array = np.where(
            leaf_mask,
            255,
            0,
        ).astype(np.uint8)

        # 2. Green overlay for the detected leaf foreground.
        leaf_overlay = _make_leaf_overlay(
            rgb_uint8,
            leaf_mask,
        )

        # 3. Candidate abnormal-colour mask restricted to the leaf region.
        damage_mask = _find_potentially_abnormal_colours(
            rgb,
            leaf_mask,
        )

        damage_mask_array = np.where(
            damage_mask,
            255,
            0,
        ).astype(np.uint8)

        # 4. Red overlay for the candidate abnormal-colour pixels.
        damage_overlay = _make_damage_overlay(
            rgb_uint8,
            damage_mask,
        )

        affected_pixels = int(np.count_nonzero(damage_mask))
        percentage = round(
            100.0 * affected_pixels / total_leaf_pixels,
            1,
        )

        if percentage < 5:
            label = "Low visible discoloration"
        elif percentage < 15:
            label = "Moderate visible discoloration"
        else:
            label = "High visible discoloration"

        return {
            "available": True,
            "label": label,
            "percent": percentage,
            "message": (
                "Experimental estimate of segmented leaf pixels "
                "with potentially abnormal colours. It does not "
                "confirm disease severity."
            ),
            "method": method,
            "mask_image": _encode_png(mask_array),
            "overlay_image": _encode_png(leaf_overlay),
            "damage_mask_image": _encode_png(damage_mask_array),
            "damage_overlay_image": _encode_png(damage_overlay),
        }

    except Exception:
        return _empty_result(
            "Visible-damage estimation failed for this image. "
            "The disease prediction may still be available."
        )

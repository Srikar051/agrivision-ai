"""Evaluation metrics for annotated leaf and lesion masks.

This module measures agreement with reference annotations.
It does not establish that annotations are biologically correct.
"""

import numpy as np


def _binary_mask(mask, name):
    array = np.asarray(mask)

    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty 2D mask")

    if not (
        np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError(f"{name} must be numeric or boolean")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")

    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only 0 and 1")

    return array.astype(bool)


def segmentation_metrics(predicted, reference):
    """Compute binary IoU and Dice.

    Both empty masks are considered a perfect match.
    """

    pred = _binary_mask(predicted, "predicted")
    ref = _binary_mask(reference, "reference")

    if pred.shape != ref.shape:
        raise ValueError("Mask shapes must match")

    intersection = int(np.count_nonzero(pred & ref))
    union = int(np.count_nonzero(pred | ref))

    pred_count = int(np.count_nonzero(pred))
    ref_count = int(np.count_nonzero(ref))

    iou = intersection / union if union else 1.0

    denominator = pred_count + ref_count
    dice = (
        2.0 * intersection / denominator
        if denominator else 1.0
    )

    return {
        "iou": float(iou),
        "dice": float(dice),
        "intersection_pixels": intersection,
        "union_pixels": union,
    }


def affected_leaf_percentage(leaf_mask, lesion_mask):
    """Calculate lesion area as a percentage of leaf area."""

    leaf = _binary_mask(leaf_mask, "leaf_mask")
    lesion = _binary_mask(lesion_mask, "lesion_mask")

    if leaf.shape != lesion.shape:
        raise ValueError("Mask shapes must match")

    leaf_pixels = int(np.count_nonzero(leaf))

    if leaf_pixels == 0:
        raise ValueError("Leaf mask is empty")

    if np.any(lesion & ~leaf):
        raise ValueError("Lesion pixels must lie inside leaf mask")

    lesion_pixels = int(np.count_nonzero(lesion))

    return 100.0 * lesion_pixels / leaf_pixels


def severity_absolute_error(
    predicted_leaf,
    predicted_lesion,
    reference_leaf,
    reference_lesion,
):
    """Return absolute error in percentage points."""

    predicted_percent = affected_leaf_percentage(
        predicted_leaf, predicted_lesion
    )
    reference_percent = affected_leaf_percentage(
        reference_leaf, reference_lesion
    )

    return {
        "predicted_percent": predicted_percent,
        "reference_percent": reference_percent,
        "absolute_error_pp": abs(
            predicted_percent - reference_percent
        ),
    }

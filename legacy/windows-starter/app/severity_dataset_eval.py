"""Evaluate paired leaf and lesion PNG masks.

Inputs must be binary PNGs containing only 0 and 255.
No resizing or automatic thresholding is performed.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.severity_validation import (
    segmentation_metrics,
    severity_absolute_error,
)


MASK_NAMES = (
    "predicted_leaf",
    "predicted_lesion",
    "reference_leaf",
    "reference_lesion",
)


def read_binary_png(path):
    path = Path(path)

    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected PNG: {path}")

        if image.mode not in ("1", "L"):
            raise ValueError(f"Expected grayscale mask: {path}")

        array = np.asarray(image.convert("L"))

    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"Invalid mask: {path}")

    if not np.all((array == 0) | (array == 255)):
        raise ValueError(f"Mask must contain only 0/255: {path}")

    return array == 255


def evaluate_sample(folder):
    folder = Path(folder)

    masks = {
        name: read_binary_png(folder / f"{name}.png")
        for name in MASK_NAMES
    }

    shapes = {mask.shape for mask in masks.values()}

    if len(shapes) != 1:
        raise ValueError(f"Mask dimensions differ: {folder}")

    leaf_metrics = segmentation_metrics(
        masks["predicted_leaf"],
        masks["reference_leaf"],
    )

    lesion_metrics = segmentation_metrics(
        masks["predicted_lesion"],
        masks["reference_lesion"],
    )

    severity = severity_absolute_error(
        masks["predicted_leaf"],
        masks["predicted_lesion"],
        masks["reference_leaf"],
        masks["reference_lesion"],
    )

    return {
        "sample_id": folder.name,
        "leaf_iou": leaf_metrics["iou"],
        "leaf_dice": leaf_metrics["dice"],
        "lesion_iou": lesion_metrics["iou"],
        "lesion_dice": lesion_metrics["dice"],
        **severity,
    }


def evaluate_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.is_dir():
        raise ValueError("Dataset directory does not exist")

    folders = sorted(
        path for path in dataset_dir.iterdir()
        if path.is_dir()
    )

    if not folders:
        raise ValueError("No sample directories found")

    samples = [evaluate_sample(folder) for folder in folders]

    metric_names = (
        "leaf_iou",
        "leaf_dice",
        "lesion_iou",
        "lesion_dice",
        "absolute_error_pp",
    )

    means = {
        name: float(np.mean([s[name] for s in samples]))
        for name in metric_names
    }

    return {
        "schema_version": 1,
        "sample_count": len(samples),
        "means": means,
        "samples": samples,
        "validation_status": "not_established",
        "note": (
            "Metric calculations alone do not establish "
            "annotation quality or agricultural validity."
        ),
    }


def save_report(report, output_path):
    output_path = Path(output_path)

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite report: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return output_path

"""Crop-independent dataset manifest validation.

This module validates metadata and file references.
It does not validate agronomic diagnoses or annotation quality.
"""

import json
import re
from pathlib import Path

from PIL import Image


SAMPLE_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

REQUIRED_FIELDS = (
    "sample_id",
    "crop",
    "condition",
    "image",
    "reference_leaf",
    "reference_lesion",
    "split",
    "annotation_status",
)

SPLITS = {"train", "development", "test"}

ANNOTATION_STATUSES = {
    "unreviewed",
    "reviewed",
    "expert_verified",
}


def _safe_relative_path(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("File path must be a nonempty string")

    relative = Path(value)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Absolute or traversal paths are forbidden")

    target = (root / relative).resolve()
    base = root.resolve()

    if not target.is_relative_to(base):
        raise ValueError("Path escapes dataset root")

    if not target.is_file():
        raise ValueError(f"Missing dataset file: {value}")

    return target


def validate_manifest(dataset_root, manifest):
    root = Path(dataset_root)

    if not root.is_dir():
        raise ValueError("Dataset root does not exist")

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be an object")

    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")

    samples = manifest.get("samples")

    if not isinstance(samples, list) or not samples:
        raise ValueError("Manifest requires samples")

    identifiers = set()
    validated = []

    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Each sample must be an object")

        for field in REQUIRED_FIELDS:
            if field not in sample:
                raise ValueError(f"Missing field: {field}")

        sample_id = sample["sample_id"]

        if not isinstance(sample_id, str) or not SAMPLE_ID.fullmatch(sample_id):
            raise ValueError("Invalid sample ID")

        if sample_id in identifiers:
            raise ValueError("Duplicate sample ID")

        identifiers.add(sample_id)

        for field in ("crop", "condition"):
            value = sample[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {field}")

        if sample["split"] not in SPLITS:
            raise ValueError("Invalid dataset split")

        if sample["annotation_status"] not in ANNOTATION_STATUSES:
            raise ValueError("Invalid annotation status")

        image = _safe_relative_path(root, sample["image"])
        leaf = _safe_relative_path(root, sample["reference_leaf"])
        lesion = _safe_relative_path(root, sample["reference_lesion"])

        with Image.open(image) as source:
            image_size = source.size

        with Image.open(leaf) as mask:
            leaf_size = mask.size

        with Image.open(lesion) as mask:
            lesion_size = mask.size

        if image_size != leaf_size or image_size != lesion_size:
            raise ValueError(
                f"Annotation dimensions differ: {sample_id}"
            )

        validated.append({
            "sample_id": sample_id,
            "crop": sample["crop"].strip(),
            "condition": sample["condition"].strip(),
            "split": sample["split"],
            "annotation_status": sample["annotation_status"],
            "image_size": list(image_size),
        })

    return {
        "schema_version": 1,
        "sample_count": len(validated),
        "samples": validated,
        "agricultural_validation": "not_established",
    }


def load_and_validate(dataset_root, manifest_path):
    root = Path(dataset_root)
    path = _safe_relative_path(root, manifest_path)

    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    return validate_manifest(root, manifest)

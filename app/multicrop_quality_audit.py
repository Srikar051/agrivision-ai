"""Strict multi-crop annotation and split-integrity audit.

Technical checks do not establish agricultural validity.
"""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from app.multicrop_dataset import (
    validate_manifest,
    _safe_relative_path,
)
from app.severity_dataset_eval import read_binary_png


def _required_text(sample, key):
    value = sample.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{sample['sample_id']}: missing {key}"
        )

    return value.strip()


def _image_fingerprint(path):
    """Hash decoded RGB pixels and dimensions, not filenames."""

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size

        digest = hashlib.sha256()
        digest.update(
            f"{width}x{height}:RGB:".encode("ascii")
        )
        digest.update(rgb.tobytes())

    return digest.hexdigest()


def audit_multicrop_dataset(root, manifest):
    """Validate annotations, provenance and exact split duplicates."""

    root = Path(root)
    baseline = validate_manifest(root, manifest)

    fingerprints = {}
    samples = []

    for sample in manifest["samples"]:
        sample_id = sample["sample_id"]

        source = _required_text(sample, "image_source")
        annotator = _required_text(
            sample, "annotation_provenance"
        )

        image_path = _safe_relative_path(
            root, sample["image"]
        )

        leaf_path = _safe_relative_path(
            root, sample["reference_leaf"]
        )

        lesion_path = _safe_relative_path(
            root, sample["reference_lesion"]
        )

        leaf = read_binary_png(leaf_path)
        lesion = read_binary_png(lesion_path)

        if not np.any(leaf):
            raise ValueError(
                f"{sample_id}: leaf annotation is empty"
            )

        if np.any(lesion & ~leaf):
            raise ValueError(
                f"{sample_id}: lesion outside leaf"
            )

        fingerprint = _image_fingerprint(image_path)
        split = sample["split"]

        if fingerprint in fingerprints:
            previous = fingerprints[fingerprint]

            if previous["split"] != split:
                raise ValueError(
                    f"Exact image duplicate across splits: "
                    f"{previous['sample_id']} and {sample_id}"
                )
        else:
            fingerprints[fingerprint] = {
                "sample_id": sample_id,
                "split": split,
            }

        samples.append({
            "sample_id": sample_id,
            "crop": sample["crop"],
            "condition": sample["condition"],
            "split": split,
            "image_source": source,
            "annotation_provenance": annotator,
            "leaf_pixels": int(np.count_nonzero(leaf)),
            "lesion_pixels": int(np.count_nonzero(lesion)),
            "image_sha256": fingerprint,
        })

    return {
        "schema_version": 1,
        "sample_count": baseline["sample_count"],
        "samples": samples,
        "technical_audit": "passed",
        "agricultural_validation": "not_established",
        "limitations": [
            "No expert diagnosis verification",
            "No near-duplicate image detection",
            "No plant, farm, or acquisition-group leakage check",
            "No annotation agreement assessment",
        ],
    }

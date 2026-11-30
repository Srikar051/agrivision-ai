"""Tests for crop-independent dataset manifests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.multicrop_dataset import validate_manifest


def create_sample(root, sample_id, crop):
    image = Image.new("RGB", (16, 16), "green")
    image.save(root / f"{sample_id}.png")

    leaf = np.ones((16, 16), dtype=np.uint8) * 255
    lesion = np.zeros((16, 16), dtype=np.uint8)

    Image.fromarray(leaf).save(
        root / f"{sample_id}_leaf.png"
    )
    Image.fromarray(lesion).save(
        root / f"{sample_id}_lesion.png"
    )

    return {
        "sample_id": sample_id,
        "crop": crop,
        "condition": "synthetic_example",
        "image": f"{sample_id}.png",
        "reference_leaf": f"{sample_id}_leaf.png",
        "reference_lesion": f"{sample_id}_lesion.png",
        "split": "development",
        "annotation_status": "unreviewed",
    }


class MultiCropManifestTests(unittest.TestCase):

    def test_multiple_crops_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            samples = [
                create_sample(root, "sample_a", "rice"),
                create_sample(root, "sample_b", "wheat"),
                create_sample(root, "sample_c", "cotton"),
            ]

            result = validate_manifest(
                root,
                {"schema_version": 1, "samples": samples},
            )

            self.assertEqual(result["sample_count"], 3)
            self.assertEqual(
                {s["crop"] for s in result["samples"]},
                {"rice", "wheat", "cotton"},
            )
            self.assertEqual(
                result["agricultural_validation"],
                "not_established",
            )

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            sample = create_sample(root, "same", "maize")

            with self.assertRaises(ValueError):
                validate_manifest(
                    root,
                    {
                        "schema_version": 1,
                        "samples": [sample, sample.copy()],
                    },
                )

    def test_missing_annotation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = create_sample(root, "sample_a", "millet")

            sample["reference_lesion"] = "missing.png"

            with self.assertRaises(ValueError):
                validate_manifest(
                    root,
                    {"schema_version": 1, "samples": [sample]},
                )

    def test_dimension_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = create_sample(root, "sample_a", "chilli")

            Image.new("L", (8, 8)).save(
                root / "sample_a_lesion.png"
            )

            with self.assertRaises(ValueError):
                validate_manifest(
                    root,
                    {"schema_version": 1, "samples": [sample]},
                )

    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = create_sample(root, "sample_a", "banana")

            sample["image"] = "../outside.png"

            with self.assertRaises(ValueError):
                validate_manifest(
                    root,
                    {"schema_version": 1, "samples": [sample]},
                )


if __name__ == "__main__":
    unittest.main()

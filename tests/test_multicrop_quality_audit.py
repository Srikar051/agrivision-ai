"""Tests for multi-crop annotation quality audit."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.multicrop_quality_audit import (
    audit_multicrop_dataset,
)


def make_sample(root, sample_id, split, color):
    Image.new("RGB", (16, 16), color).save(
        root / f"{sample_id}.png"
    )

    leaf = np.ones((16, 16), dtype=np.uint8) * 255
    lesion = np.zeros((16, 16), dtype=np.uint8)
    lesion[:4, :] = 255

    Image.fromarray(leaf).save(
        root / f"{sample_id}_leaf.png"
    )

    Image.fromarray(lesion).save(
        root / f"{sample_id}_lesion.png"
    )

    return {
        "sample_id": sample_id,
        "crop": "rice",
        "condition": "synthetic_example",
        "image": f"{sample_id}.png",
        "reference_leaf": f"{sample_id}_leaf.png",
        "reference_lesion": f"{sample_id}_lesion.png",
        "split": split,
        "annotation_status": "unreviewed",
        "image_source": "synthetic_test_fixture",
        "annotation_provenance": "programmatic_fixture",
    }


class MultiCropQualityTests(unittest.TestCase):

    def test_valid_multicrop_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            a = make_sample(
                root, "sample_a", "development", "green"
            )
            b = make_sample(
                root, "sample_b", "test", "yellow"
            )
            b["crop"] = "maize"

            report = audit_multicrop_dataset(
                root,
                {"schema_version": 1, "samples": [a, b]},
            )

            self.assertEqual(report["sample_count"], 2)
            self.assertEqual(
                report["technical_audit"], "passed"
            )
            self.assertEqual(
                report["agricultural_validation"],
                "not_established",
            )

    def test_lesion_outside_leaf_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = make_sample(
                root, "sample_a", "development", "green"
            )

            leaf = np.zeros((16, 16), dtype=np.uint8)
            leaf[8:, :] = 255

            Image.fromarray(leaf).save(
                root / "sample_a_leaf.png"
            )

            with self.assertRaises(ValueError):
                audit_multicrop_dataset(
                    root,
                    {"schema_version": 1, "samples": [sample]},
                )

    def test_nonbinary_mask_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = make_sample(
                root, "sample_a", "development", "green"
            )

            lesion = np.zeros((16, 16), dtype=np.uint8)
            lesion[0, 0] = 128

            Image.fromarray(lesion).save(
                root / "sample_a_lesion.png"
            )

            with self.assertRaises(ValueError):
                audit_multicrop_dataset(
                    root,
                    {"schema_version": 1, "samples": [sample]},
                )

    def test_cross_split_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            a = make_sample(
                root, "sample_a", "development", "green"
            )
            b = make_sample(
                root, "sample_b", "test", "green"
            )

            with self.assertRaises(ValueError):
                audit_multicrop_dataset(
                    root,
                    {"schema_version": 1, "samples": [a, b]},
                )

    def test_missing_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = make_sample(
                root, "sample_a", "development", "green"
            )

            sample.pop("annotation_provenance")

            with self.assertRaises(ValueError):
                audit_multicrop_dataset(
                    root,
                    {"schema_version": 1, "samples": [sample]},
                )


if __name__ == "__main__":
    unittest.main()

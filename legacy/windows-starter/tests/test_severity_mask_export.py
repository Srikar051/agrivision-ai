"""Regression tests for predicted severity mask export."""

import base64
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.severity_mask_export import (
    decode_mask,
    export_predicted_masks,
)
from app.severity_dataset_eval import read_binary_png


def encode_mask(array):
    buffer = BytesIO()
    Image.fromarray(
        np.asarray(array, dtype=np.uint8)
    ).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class SeverityMaskExportTests(unittest.TestCase):

    def test_valid_binary_mask_decodes(self):
        original = np.array(
            [[0, 255], [255, 0]], dtype=np.uint8
        )
        decoded = decode_mask(encode_mask(original))
        np.testing.assert_array_equal(decoded, original)

    def test_invalid_base64_rejected(self):
        with self.assertRaises(ValueError):
            decode_mask("not valid base64!")

    def test_nonbinary_mask_rejected(self):
        with self.assertRaises(ValueError):
            decode_mask(
                encode_mask(
                    np.array([[0, 128]], dtype=np.uint8)
                )
            )

    def test_export_and_readback(self):
        leaf = np.full((8, 8), 255, dtype=np.uint8)
        lesion = np.zeros((8, 8), dtype=np.uint8)
        lesion[:2, :] = 255

        fake_result = {
            "available": True,
            "mask_image": encode_mask(leaf),
            "damage_mask_image": encode_mask(lesion),
            "method": "Synthetic test fixture",
        }

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "sample_001"

            with patch(
                "app.severity_mask_export."
                "estimate_visible_severity",
                return_value=fake_result,
            ):
                result = export_predicted_masks(
                    Image.new("RGB", (64, 64)),
                    "Tomato_Early_Blight",
                    folder,
                )

            self.assertTrue(result["experimental"])
            self.assertFalse(result["validated"])

            saved_leaf = read_binary_png(
                folder / "predicted_leaf.png"
            )
            saved_lesion = read_binary_png(
                folder / "predicted_lesion.png"
            )

            self.assertEqual(saved_leaf.shape, (8, 8))
            self.assertEqual(saved_lesion.sum(), 16)

            with self.assertRaises(FileExistsError):
                export_predicted_masks(
                    Image.new("RGB", (64, 64)),
                    "Tomato_Early_Blight",
                    folder,
                )

    def test_unavailable_result_creates_no_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "sample_001"

            with patch(
                "app.severity_mask_export."
                "estimate_visible_severity",
                return_value={"available": False},
            ):
                with self.assertRaises(ValueError):
                    export_predicted_masks(
                        Image.new("RGB", (64, 64)),
                        "Tomato_Healthy",
                        folder,
                    )

            self.assertFalse(folder.exists())

    def test_lesion_outside_leaf_rejected(self):
        leaf = np.zeros((8, 8), dtype=np.uint8)
        leaf[:4, :] = 255

        lesion = np.zeros((8, 8), dtype=np.uint8)
        lesion[7, 7] = 255

        fake_result = {
            "available": True,
            "mask_image": encode_mask(leaf),
            "damage_mask_image": encode_mask(lesion),
        }

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "sample_001"

            with patch(
                "app.severity_mask_export."
                "estimate_visible_severity",
                return_value=fake_result,
            ):
                with self.assertRaises(ValueError):
                    export_predicted_masks(
                        Image.new("RGB", (64, 64)),
                        "Tomato_Early_Blight",
                        folder,
                    )

            self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()

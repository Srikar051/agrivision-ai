"""Tests for the PNG-mask dataset evaluator."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.severity_dataset_eval import (
    evaluate_dataset,
    read_binary_png,
    save_report,
)


def write_mask(path, array):
    Image.fromarray(
        np.asarray(array, dtype=np.uint8) * 255,
        mode="L",
    ).save(path)


class DatasetEvaluationTests(unittest.TestCase):

    def test_identical_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "sample_001"
            sample.mkdir()

            leaf = np.ones((8, 8), dtype=np.uint8)
            lesion = np.zeros((8, 8), dtype=np.uint8)
            lesion[:2, :] = 1

            for prefix in ("predicted", "reference"):
                write_mask(sample / f"{prefix}_leaf.png", leaf)
                write_mask(sample / f"{prefix}_lesion.png", lesion)

            result = evaluate_dataset(directory)

            self.assertEqual(result["sample_count"], 1)
            self.assertEqual(result["means"]["leaf_iou"], 1.0)
            self.assertEqual(result["means"]["lesion_dice"], 1.0)
            self.assertEqual(result["means"]["absolute_error_pp"], 0.0)
            self.assertEqual(
                result["validation_status"], "not_established"
            )

            report = Path(directory).parent / (
                Path(directory).name + "_report.json"
            )

            try:
                save_report(result, report)
                self.assertTrue(report.is_file())

                with self.assertRaises(FileExistsError):
                    save_report(result, report)
            finally:
                report.unlink(missing_ok=True)

    def test_nonbinary_mask_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.png"

            Image.fromarray(
                np.array([[0, 128], [255, 0]], dtype=np.uint8)
            ).save(path)

            with self.assertRaises(ValueError):
                read_binary_png(path)

    def test_empty_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                evaluate_dataset(directory)


if __name__ == "__main__":
    unittest.main()

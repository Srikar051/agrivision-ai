"""Unit tests for segmentation evaluation metrics."""

import unittest
import numpy as np

from app.severity_validation import (
    segmentation_metrics,
    affected_leaf_percentage,
    severity_absolute_error,
)


class SeverityValidationTests(unittest.TestCase):

    def test_perfect_overlap(self):
        mask = np.array([[1, 0], [1, 1]])
        result = segmentation_metrics(mask, mask)
        self.assertEqual(result["iou"], 1.0)
        self.assertEqual(result["dice"], 1.0)

    def test_partial_overlap(self):
        predicted = np.array([[1, 1], [0, 0]])
        reference = np.array([[1, 0], [1, 0]])

        result = segmentation_metrics(predicted, reference)

        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertAlmostEqual(result["dice"], 0.5)

    def test_disjoint_masks(self):
        predicted = np.array([[1, 0]])
        reference = np.array([[0, 1]])

        result = segmentation_metrics(predicted, reference)

        self.assertEqual(result["iou"], 0.0)
        self.assertEqual(result["dice"], 0.0)

    def test_both_masks_empty(self):
        mask = np.zeros((2, 2), dtype=int)
        result = segmentation_metrics(mask, mask)

        self.assertEqual(result["iou"], 1.0)
        self.assertEqual(result["dice"], 1.0)

    def test_percentage(self):
        leaf = np.ones((2, 2), dtype=int)
        lesion = np.array([[1, 0], [0, 0]])

        self.assertEqual(
            affected_leaf_percentage(leaf, lesion),
            25.0,
        )

    def test_severity_error(self):
        leaf = np.ones((2, 2), dtype=int)
        predicted = np.array([[1, 1], [0, 0]])
        reference = np.array([[1, 0], [0, 0]])

        result = severity_absolute_error(
            leaf, predicted, leaf, reference
        )

        self.assertEqual(result["predicted_percent"], 50.0)
        self.assertEqual(result["reference_percent"], 25.0)
        self.assertEqual(result["absolute_error_pp"], 25.0)

    def test_mismatched_shapes_rejected(self):
        with self.assertRaises(ValueError):
            segmentation_metrics(
                np.zeros((2, 2)),
                np.zeros((3, 3)),
            )

    def test_lesion_outside_leaf_rejected(self):
        leaf = np.array([[1, 0]])
        lesion = np.array([[0, 1]])

        with self.assertRaises(ValueError):
            affected_leaf_percentage(leaf, lesion)

    def test_empty_leaf_rejected(self):
        empty = np.zeros((2, 2))

        with self.assertRaises(ValueError):
            affected_leaf_percentage(empty, empty)

    def test_nonbinary_mask_rejected(self):
        with self.assertRaises(ValueError):
            segmentation_metrics(
                np.array([[0, 255]]),
                np.array([[0, 1]]),
            )

    def test_nonfinite_mask_rejected(self):
        with self.assertRaises(ValueError):
            segmentation_metrics(
                np.array([[float("nan")]]),
                np.array([[1]]),
            )


if __name__ == "__main__":
    unittest.main()

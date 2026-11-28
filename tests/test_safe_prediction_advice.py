"""Regression tests for farmer-facing advice safety."""

import unittest

from app.safe_prediction_advice import (
    build_safe_prediction_advice,
)


class SafePredictionAdviceTests(unittest.TestCase):

    def test_review_required(self):
        result = build_safe_prediction_advice(
            "en", "Tomato___Early_blight", 0.99
        )
        self.assertEqual(result["status"], "review_required")
        self.assertFalse(result["advisory_authorized"])

    def test_template_compatible(self):
        result = build_safe_prediction_advice(
            "en", "UNTRUSTED", 0.5
        )
        self.assertIsInstance(result["title"], str)
        self.assertIsInstance(result["items"], list)
        self.assertTrue(result["items"])

    def test_high_confidence_never_authorizes(self):
        result = build_safe_prediction_advice(
            "en", "UNTRUSTED", 1.0
        )
        self.assertFalse(result["advisory_authorized"])

    def test_untrusted_class_not_reflected(self):
        result = build_safe_prediction_advice(
            "en", "UNTRUSTED_DISEASE_NAME", 1.0
        )
        text = result["title"] + " ".join(result["items"])
        self.assertNotIn("UNTRUSTED_DISEASE_NAME", text)

    def test_non_english_uses_explicit_english_notice(self):
        result = build_safe_prediction_advice(
            "hi", "UNTRUSTED", 0.9
        )
        self.assertEqual(result["language"], "en")
        self.assertFalse(result["advisory_authorized"])

    def test_no_treatment_instructions(self):
        result = build_safe_prediction_advice(
            "en", "UNTRUSTED", 0.99
        )
        text = " ".join(result["items"]).lower()
        self.assertIn("do not make", text)
        self.assertIn("consult", text)


if __name__ == "__main__":
    unittest.main()

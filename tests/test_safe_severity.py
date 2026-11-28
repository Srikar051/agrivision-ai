import unittest

from app.safe_severity import build_safe_severity_view


class SafeSeverityTests(unittest.TestCase):

    def test_numeric_severity_is_suppressed(self):
        result = build_safe_severity_view({
            "available": True,
            "percent": 92.5,
            "label": "High visible discoloration",
        })
        self.assertFalse(result["available"])
        self.assertIsNone(result["percent"])
        self.assertEqual(result["label"], "Not assessed")

    def test_missing_result_fails_closed(self):
        result = build_safe_severity_view(None)
        self.assertFalse(result["available"])
        self.assertIsNone(result["percent"])

    def test_untrusted_result_is_not_reflected(self):
        result = build_safe_severity_view({
            "message": "UNTRUSTED_SEVERITY_TEXT",
            "percent": 99.9,
        })
        self.assertNotIn(
            "UNTRUSTED_SEVERITY_TEXT",
            result["message"],
        )

    def test_visual_previews_not_public(self):
        result = build_safe_severity_view({
            "available": True,
            "mask_image": "UNTRUSTED_IMAGE",
        })
        self.assertIsNone(result["mask_image"])


if __name__ == "__main__":
    unittest.main()

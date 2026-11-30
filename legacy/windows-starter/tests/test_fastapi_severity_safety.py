"""HTTP regression for experimental severity presentation."""

import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, predictor


class SeveritySafetyHTTPTests(unittest.TestCase):

    def test_unvalidated_severity_hidden_in_prediction_page(self):
        image = Image.new("RGB", (64, 64), "green")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        classes = list(predictor.classes)
        self.assertTrue(classes)

        experimental = {
            "available": True,
            "label": "High visible discoloration",
            "percent": 87.6,
            "message": "EXPERIMENTAL_UNVERIFIED_VALUE",
            "method": "Experimental segmentation",
            "mask_image": "UNTRUSTED_MASK",
            "overlay_image": "UNTRUSTED_OVERLAY",
            "damage_mask_image": "UNTRUSTED_DAMAGE_MASK",
            "damage_overlay_image": "UNTRUSTED_DAMAGE_OVERLAY",
        }

        with patch.object(
            predictor, "ready", True
        ), patch.object(
            predictor, "preprocess",
            return_value=(image.copy(), object()),
        ), patch.object(
            predictor, "predict",
            return_value=[
                {"class_name": classes[0], "score": 0.99}
            ],
        ), patch(
            "app.main.estimate_visible_severity",
            return_value=experimental,
        ) as severity_mock, patch(
            "app.gradcam.make_gradcam",
            side_effect=RuntimeError("Grad-CAM mocked"),
        ):
            response = TestClient(app).post(
                "/predict",
                data={"language": "en"},
                files={
                    "file": (
                        "test_leaf.png",
                        buffer.getvalue(),
                        "image/png",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        severity_mock.assert_called_once()

        html = response.text

        self.assertIn(
            "Validated disease severity is unavailable",
            html,
        )

        self.assertNotIn("87.6%", html)
        self.assertNotIn("High visible discoloration", html)
        self.assertNotIn("EXPERIMENTAL_UNVERIFIED_VALUE", html)
        self.assertNotIn("UNTRUSTED_MASK", html)
        self.assertNotIn("UNTRUSTED_OVERLAY", html)
        self.assertNotIn("UNTRUSTED_DAMAGE_MASK", html)
        self.assertNotIn("UNTRUSTED_DAMAGE_OVERLAY", html)

        self.assertIn("Agricultural review required", html)


if __name__ == "__main__":
    unittest.main()

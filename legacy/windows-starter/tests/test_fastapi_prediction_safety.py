"""HTTP regression for farmer-facing prediction safety."""

import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, predictor


class PredictionSafetyHTTPTests(unittest.TestCase):

    def test_prediction_renders_review_notice(self):
        client = TestClient(app)

        image = Image.new("RGB", (64, 64), "green")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        classes = list(predictor.classes)
        self.assertTrue(classes)

        predictions = [
            {"class_name": classes[0], "score": 0.99}
        ]

        with patch.object(
            predictor, "ready", True
        ), patch.object(
            predictor, "preprocess",
            return_value=(image.copy(), object()),
        ), patch.object(
            predictor, "predict",
            return_value=predictions,
        ), patch(
            "app.main.estimate_visible_severity",
            return_value=None,
        ), patch(
            "app.gradcam.make_gradcam",
            side_effect=RuntimeError("Grad-CAM mocked"),
        ), patch(
            "app.main.get_advice",
            side_effect=AssertionError(
                "Unverified treatment advice must not run"
            ),
        ):
            response = client.post(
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
        self.assertIn(
            "Agricultural review required", response.text
        )
        self.assertIn(
            "independently verified", response.text
        )
        self.assertIn(
            "qualified local agricultural expert", response.text
        )
        self.assertIn("99.0%", response.text)


if __name__ == "__main__":
    unittest.main()

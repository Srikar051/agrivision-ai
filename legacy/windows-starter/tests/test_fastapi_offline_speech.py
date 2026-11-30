"""HTTP regression tests for safe offline speech."""

import io
import unittest
import wave
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app, SUPPORTED_CLASSES
from app.offline_speech_bridge import BridgeResult


def make_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(22050)
        audio.writeframes(b"\x00\x00" * 2205)
    return buffer.getvalue()


class FastAPISpeechTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.payload = {
            "class_name": sorted(SUPPORTED_CLASSES)[0],
            "language": "en",
            "score": 0.99,
        }

    def test_english_returns_safe_wav_without_online_tts(self):
        sample = make_wav()

        with patch(
            "app.main.generate_safe_wav",
            return_value=BridgeResult(
                "review_required", sample, "audio/wav", False
            ),
        ) as bridge, patch(
            "app.main.create_speech",
            side_effect=AssertionError("Online TTS called"),
        ), patch(
            "app.main.get_advice",
            side_effect=AssertionError("Unverified advice called"),
        ):
            response = self.client.post(
                "/speech", json=self.payload
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.headers["content-type"].startswith("audio/wav")
        )
        self.assertEqual(response.content, sample)
        bridge.assert_called_once_with()

    def test_hindi_fails_closed(self):
        with patch("app.main.generate_safe_wav") as bridge:
            response = self.client.post(
                "/speech",
                json={**self.payload, "language": "hi"},
            )

        self.assertEqual(response.status_code, 503)
        bridge.assert_not_called()

    def test_bridge_failure_returns_503(self):
        with patch(
            "app.main.generate_safe_wav",
            return_value=BridgeResult(
                "unavailable", b"", "", False
            ),
        ):
            response = self.client.post(
                "/speech", json=self.payload
            )

        self.assertEqual(response.status_code, 503)

    def test_unknown_class_rejected(self):
        with patch("app.main.generate_safe_wav") as bridge:
            response = self.client.post(
                "/speech",
                json={
                    **self.payload,
                    "class_name": "UNTRUSTED_CLASS",
                },
            )

        self.assertEqual(response.status_code, 400)
        bridge.assert_not_called()


if __name__ == "__main__":
    unittest.main()

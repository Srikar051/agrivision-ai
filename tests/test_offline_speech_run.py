"""Regression tests for subprocess.run speech bridge."""

import io
import subprocess
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

from app.offline_speech_bridge import (
    MAX_WAV_BYTES,
    generate_safe_wav,
)


def make_wav():
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(22050)
        audio.writeframes(b"\x00\x00" * 2205)

    return buffer.getvalue()


def fake_run(audio=b"", returncode=0):
    def run(command, stdout, stderr, timeout, check):
        stdout.write(audio)
        return SimpleNamespace(returncode=returncode)
    return run


class RunBridgeTests(unittest.TestCase):

    def test_valid_audio(self):
        sample = make_wav()

        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=fake_run(sample),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "review_required")
        self.assertEqual(result.audio, sample)
        self.assertEqual(result.media_type, "audio/wav")
        self.assertFalse(result.advisory_authorized)

    def test_nonzero_exit(self):
        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=fake_run(make_wav(), 2),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_oversized_output(self):
        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=fake_run(
                b"x" * (MAX_WAV_BYTES + 1)
            ),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_timeout(self):
        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=subprocess.TimeoutExpired(
                cmd="wsl.exe",
                timeout=45,
            ),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertFalse(result.advisory_authorized)

    def test_missing_wsl(self):
        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=FileNotFoundError("wsl.exe missing"),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_malformed_wav(self):
        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=fake_run(b"RIFFinvalid"),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_no_browser_arguments(self):
        with self.assertRaises(TypeError):
            generate_safe_wav(
                language="en",
                class_name="Untrusted",
                score=1.0,
            )


if __name__ == "__main__":
    unittest.main()

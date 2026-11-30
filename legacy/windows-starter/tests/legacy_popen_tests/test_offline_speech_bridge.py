"""Windows regression tests for the offline speech bridge.

These tests use the current subprocess.Popen interface.
"""

import io
import subprocess
import unittest
import wave
from unittest.mock import patch

from app.offline_speech_bridge import (
    BridgeResult,
    MAX_WAV_BYTES,
    PROCESS_TIMEOUT_SECONDS,
    _valid_wav,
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


class FakeProcess:
    def __init__(self, output=b"", returncode=0):
        self.stdout = io.BytesIO(output)
        self.returncode = returncode
        self.killed = False

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.killed = True


class BridgeTests(unittest.TestCase):

    def test_valid_wav(self):
        self.assertTrue(_valid_wav(make_wav()))

    def test_empty_audio_rejected(self):
        self.assertFalse(_valid_wav(b""))

    def test_malformed_audio_rejected(self):
        self.assertFalse(_valid_wav(b"RIFFinvalid"))

    def test_oversized_audio_rejected(self):
        self.assertFalse(
            _valid_wav(b"x" * (MAX_WAV_BYTES + 1))
        )

    def test_non_bytes_rejected(self):
        self.assertFalse(_valid_wav("not bytes"))

    def test_timeout_fails_closed(self):
        process = FakeProcess(make_wav())

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ), patch.object(
            process,
            "wait",
            side_effect=subprocess.TimeoutExpired(
                cmd="wsl.exe",
                timeout=PROCESS_TIMEOUT_SECONDS,
            ),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)
        self.assertTrue(process.killed)

    def test_missing_executable_fails_closed(self):
        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            side_effect=FileNotFoundError("missing WSL"),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)

    def test_nonzero_exit_fails_closed(self):
        process = FakeProcess(make_wav(), returncode=2)

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_successful_mocked_audio(self):
        sample = make_wav()
        process = FakeProcess(sample)

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertIsInstance(result, BridgeResult)
        self.assertEqual(result.status, "review_required")
        self.assertEqual(result.audio, sample)
        self.assertEqual(result.media_type, "audio/wav")
        self.assertFalse(result.advisory_authorized)

    def test_oversized_subprocess_output_fails_closed(self):
        process = FakeProcess(b"x" * (MAX_WAV_BYTES + 1))

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)
        self.assertTrue(process.killed)

    def test_bridge_accepts_no_browser_arguments(self):
        with self.assertRaises(TypeError):
            generate_safe_wav(
                language="en",
                class_name="Tomato___Late_blight",
                score=1.0,
            )


if __name__ == "__main__":
    unittest.main()

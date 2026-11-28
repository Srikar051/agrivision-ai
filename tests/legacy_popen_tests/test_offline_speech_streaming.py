"""Focused tests for Windows bounded speech streaming."""

import io
import subprocess
import threading
import unittest
import wave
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


class FakeProcess:
    def __init__(self, output=b"", returncode=0):
        self.stdout = io.BytesIO(output)
        self.returncode = returncode
        self.killed = False
        self.wait_calls = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        return self.returncode

    def kill(self):
        self.killed = True


class StreamingBridgeTests(unittest.TestCase):

    def test_successful_wav(self):
        process = FakeProcess(make_wav())

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "review_required")
        self.assertEqual(result.media_type, "audio/wav")
        self.assertFalse(result.advisory_authorized)
        self.assertEqual(result.audio, make_wav())
        self.assertFalse(process.killed)

    def test_oversized_output_fails_closed(self):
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

    def test_nonzero_exit_fails_closed(self):
        process = FakeProcess(make_wav(), returncode=3)

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)

    def test_missing_wsl_fails_closed(self):
        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            side_effect=FileNotFoundError("WSL unavailable"),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_reader_timeout_fails_closed(self):
        process = FakeProcess()
        blocked = threading.Event()

        class BlockingStream:
            def read(self, count):
                blocked.wait(2)
                return b""

            def close(self):
                blocked.set()

        process.stdout = BlockingStream()

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ), patch(
            "app.offline_speech_bridge.PROCESS_TIMEOUT_SECONDS",
            0.01,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertTrue(process.killed)
        blocked.set()

    def test_malformed_wav_fails_closed(self):
        process = FakeProcess(b"RIFFinvalid")

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")

    def test_no_browser_text_arguments(self):
        with self.assertRaises(TypeError):
            generate_safe_wav(
                class_name="Unverified disease",
                score=1.0,
            )


if __name__ == "__main__":
    unittest.main()

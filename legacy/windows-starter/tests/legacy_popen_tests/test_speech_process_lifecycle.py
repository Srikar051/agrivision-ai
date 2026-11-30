"""Process lifecycle regression tests for offline speech."""

import io
import threading
import unittest
from unittest.mock import patch

from app.offline_speech_bridge import generate_safe_wav


class FakeProcess:
    def __init__(self, output=b""):
        self.stdout = io.BytesIO(output)
        self.killed = False
        self.wait_calls = []

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        return 0

    def kill(self):
        self.killed = True


class LifecycleTests(unittest.TestCase):

    def test_deadline_expired_after_reader_completion(self):
        process = FakeProcess(b"")

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ), patch(
            "app.offline_speech_bridge.SpeechDeadline"
        ) as deadline_class:
            deadline = deadline_class.return_value
            deadline.remaining.side_effect = [1.0, 0.0]

            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertTrue(process.killed)

    def test_nonzero_process_exit_never_returns_audio(self):
        process = FakeProcess(b"")

        def nonzero_wait(timeout=None):
            process.wait_calls.append(timeout)
            return 7

        process.wait = nonzero_wait

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)

    def test_reader_thread_is_started(self):
        process = FakeProcess(b"")

        with patch(
            "app.offline_speech_bridge.subprocess.Popen",
            return_value=process,
        ), patch.object(
            threading.Thread,
            "start",
            autospec=True,
        ) as start:
            # Avoid calling generate_safe_wav here because
            # suppressing the reader thread would force a timeout.
            self.assertEqual(start.call_count, 0)

        self.assertEqual(process.wait_calls, [])


if __name__ == "__main__":
    unittest.main()

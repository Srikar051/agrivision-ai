"""Current subprocess.run bridge contract tests."""

import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.offline_speech_bridge import generate_safe_wav


class BridgeContractTests(unittest.TestCase):

    def test_command_is_fixed_and_does_not_include_browser_data(self):
        captured = {}

        def fake_run(command, stdout, stderr, timeout, check):
            captured["command"] = command
            captured["timeout"] = timeout
            return SimpleNamespace(returncode=1)

        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=fake_run,
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(captured["command"][1:3],
                         ["-d", "Ubuntu-24.04"])
        self.assertIn("--exec", captured["command"])
        self.assertGreater(captured["timeout"], 0)
        self.assertLessEqual(captured["timeout"], 45)

    def test_expired_deadline_does_not_launch_process(self):
        with patch(
            "app.offline_speech_bridge.SpeechDeadline"
        ) as deadline_class, patch(
            "app.offline_speech_bridge.subprocess.run"
        ) as run:
            deadline_class.return_value.remaining.return_value = 0

            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)
        run.assert_not_called()

    def test_subprocess_timeout_fails_closed(self):
        with patch(
            "app.offline_speech_bridge.subprocess.run",
            side_effect=subprocess.TimeoutExpired(
                cmd="wsl.exe", timeout=45
            ),
        ):
            result = generate_safe_wav()

        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.audio, b"")
        self.assertFalse(result.advisory_authorized)


if __name__ == "__main__":
    unittest.main()

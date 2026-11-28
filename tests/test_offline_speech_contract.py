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
        import os
        from app import offline_speech_bridge as bridge

        if os.name == "nt":
            expected_command = [
                bridge.WSL_EXECUTABLE,
                "-d", bridge.WSL_DISTRIBUTION,
                "--cd", bridge.WSL_PROJECT,
                "--exec", bridge.WSL_PYTHON,
                "-c", bridge.LINUX_SCRIPT,
            ]
        else:
            expected_command = [
                bridge.WSL_PYTHON,
                "-c",
                "import sys; sys.path.insert(0, "
                + repr(bridge.WSL_PROJECT) + ");\n" + bridge.LINUX_SCRIPT,
            ]

        self.assertEqual(captured["command"], expected_command)
        if os.name == "nt":
            self.assertIn("--exec", captured["command"])
        else:
            self.assertNotIn("--exec", captured["command"])
            self.assertEqual(captured["command"][0], bridge.WSL_PYTHON)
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

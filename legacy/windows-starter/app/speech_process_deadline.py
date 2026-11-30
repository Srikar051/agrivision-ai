"""Monotonic deadline tracking for offline speech subprocesses.

This module does not launch processes or authorize advice.
"""

import math
import time


class SpeechDeadline:
    """Track a fixed elapsed-time budget."""

    def __init__(self, timeout_seconds: float):
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 120
        ):
            raise ValueError("Invalid speech timeout.")

        self._deadline = time.monotonic() + timeout_seconds

    def remaining(self) -> float:
        """Return nonnegative seconds remaining."""
        return max(0.0, self._deadline - time.monotonic())

    def expired(self) -> bool:
        """Return whether the deadline has passed."""
        return self.remaining() <= 0.0

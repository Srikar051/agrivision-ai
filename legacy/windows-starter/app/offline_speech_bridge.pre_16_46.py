"""Fail-closed Windows-to-WSL offline speech bridge.

Development-only integration. Not an ARM deployment backend.
Only a fixed English safety message may be synthesized.
"""

import io
import subprocess
import threading
import wave

from app.speech_process_deadline import SpeechDeadline
from dataclasses import dataclass

WSL_EXECUTABLE = r"C:\Windows\System32\wsl.exe"
WSL_DISTRIBUTION = "Ubuntu-24.04"
WSL_PROJECT = "/home/ssand/agrivision-executorch"
WSL_PYTHON = WSL_PROJECT + "/.venv/bin/python"

MAX_WAV_BYTES = 2 * 1024 * 1024
PROCESS_TIMEOUT_SECONDS = 45

LINUX_SCRIPT = """
import sys
from integration.safe_offline_speech import generate_safe_offline_speech

result = generate_safe_offline_speech(
    language="en",
    class_name="UNTRUSTED",
    score=0.0,
)

if (
    result.status != "review_required"
    or result.advisory_authorized
    or result.media_type != "audio/wav"
):
    raise SystemExit(2)

sys.stdout.buffer.write(result.audio)
"""


@dataclass(frozen=True)
class BridgeResult:
    status: str
    audio: bytes
    media_type: str
    advisory_authorized: bool


def _valid_wav(data: bytes) -> bool:
    if (
        not isinstance(data, bytes)
        or len(data) < 44
        or len(data) > MAX_WAV_BYTES
        or not data.startswith(b"RIFF")
    ):
        return False

    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            if audio.getcomptype() != "NONE":
                return False

            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frames = audio.getnframes()

            if channels != 1:
                return False

            if sample_width not in (1, 2, 3, 4):
                return False

            if sample_rate <= 0:
                return False

            duration = frames / sample_rate

            if not 0 < duration <= 120:
                return False

            pcm = audio.readframes(frames)

            if len(pcm) != frames * channels * sample_width:
                return False

        return True

    except (EOFError, OSError, ValueError, wave.Error):
        return False


def generate_safe_wav() -> BridgeResult:
    """Generate a fixed safety message; never accept client text."""

    command = [
        WSL_EXECUTABLE,
        "-d",
        WSL_DISTRIBUTION,
        "--cd",
        WSL_PROJECT,
        "--exec",
        WSL_PYTHON,
        "-c",
        LINUX_SCRIPT,
    ]

    output = bytearray()
    exceeded = threading.Event()
    finished = threading.Event()
    errors = []

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, ValueError):
        return BridgeResult("unavailable", b"", "", False)

    def read_output():
        try:
            while True:
                chunk = process.stdout.read(65536)

                if not chunk:
                    break

                if len(output) + len(chunk) > MAX_WAV_BYTES:
                    exceeded.set()
                    break

                output.extend(chunk)

        except (OSError, ValueError) as exc:
            errors.append(exc)

        finally:
            finished.set()

    reader = threading.Thread(
        target=read_output,
        daemon=True,
    )

    reader.start()

    deadline = SpeechDeadline(PROCESS_TIMEOUT_SECONDS)

    try:
        if not finished.wait(deadline.remaining()):
            process.kill()
            process.wait(timeout=5)
            return BridgeResult("unavailable", b"", "", False)

        if exceeded.is_set() or errors:
            process.kill()
            process.wait(timeout=5)
            return BridgeResult("unavailable", b"", "", False)

        remaining = deadline.remaining()

        if remaining <= 0:
            process.kill()
            process.wait(timeout=5)
            return BridgeResult("unavailable", b"", "", False)

        return_code = process.wait(timeout=remaining)

        if return_code != 0:
            return BridgeResult("unavailable", b"", "", False)

    except (OSError, subprocess.TimeoutExpired):
        process.kill()
        return BridgeResult("unavailable", b"", "", False)

    finally:
        if process.stdout:
            process.stdout.close()

    audio_bytes = bytes(output)

    if not _valid_wav(audio_bytes):
        return BridgeResult("unavailable", b"", "", False)

    return BridgeResult(
        status="review_required",
        audio=audio_bytes,
        media_type="audio/wav",
        advisory_authorized=False,
    )

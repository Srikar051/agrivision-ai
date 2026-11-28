"""Render advisory text as WAV using the local speech engine."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

router = APIRouter()


class AdviceVoiceRequest(BaseModel):
    language: str = Field(pattern=r"^[a-z]{2,3}$")
    text: str = Field(min_length=1, max_length=3000)


@router.post("/advice-voice.wav")
def speak_advice(payload: AdviceVoiceRequest, request: Request):
    if not request.client or request.client.host not in {
        "127.0.0.1", "::1", "testclient",
    }:
        raise HTTPException(403, "Local access only")

    text = payload.text.strip()
    if not text:
        raise HTTPException(422, "Advice text is empty")

    recorded = read_advice_clips(payload.language, text)
    if recorded is not None:
        return Response(recorded, media_type="audio/wav")
    if payload.language in {"te", "or"}:
        raise HTTPException(503, "This advice has no matching local voice clip yet")

    with TemporaryDirectory() as directory:
        output = Path(directory) / "advice.wav"
        for executable in ("espeak-ng", "espeak"):
            engine = shutil.which(executable)
            if not engine:
                continue
            output.unlink(missing_ok=True)
            try:
                result = subprocess.run(
                    [engine, "-v", payload.language, "-s", "145",
                     "-w", str(output), "--stdin"],
                    input=text,
                    encoding="utf-8",
                    capture_output=True,
                    timeout=15,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if result.returncode == 0 and output.is_file():
                audio = output.read_bytes()
                if len(audio) > 44 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
                    return Response(audio, media_type="audio/wav")
    raise HTTPException(503, "No installed offline voice for this language")


def clip_path(language, text):
    from hashlib import sha256

    digest = sha256(text.strip().encode("utf-8")).hexdigest()
    return Path(__file__).resolve().parents[1] / "models" / "advice_voice_clips" / f"{language}-{digest}.wav"


def read_advice_clips(language, text):
    import io
    import wave

    paths = [clip_path(language, line) for line in text.splitlines() if line.strip()]
    if not paths or not all(path.is_file() for path in paths):
        return None

    output = io.BytesIO()
    with wave.open(output, "wb") as joined:
        for index, path in enumerate(paths):
            with wave.open(str(path), "rb") as clip:
                if index == 0:
                    joined.setparams(clip.getparams())
                else:
                    joined.writeframes(b"\0" * (clip.getframerate() // 3) * 2)
                joined.writeframes(clip.readframes(clip.getnframes()))
    return output.getvalue()

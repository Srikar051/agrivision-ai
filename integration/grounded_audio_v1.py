"""Offline narration of stored multilingual guidance."""
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.offline_speech_bridge import _valid_wav
from integration.grounded_guidance_v1 import build_guidance
from integration.multilingual_review_v1 import CATALOG

router = APIRouter(tags=["multilingual-guidance"])


class GuidanceAudioRequest(BaseModel):
    class_name: str = Field(min_length=1, max_length=200)
    language: Literal["en", "te", "hi"]
    action_ids: list[str] = Field(max_length=10)


INTRO = {
    "en": "These are general source-backed options for an unconfirmed model result. Local applicability has not been verified.",
    "te": "ఇవి నిర్ధారించని నమూనా ఫలితానికి సంబంధించిన సాధారణ ఆధారిత సూచనలు. స్థానిక అనుకూలత నిర్ధారించబడలేదు.",
    "hi": "ये अपुष्ट मॉडल परिणाम के लिए सामान्य स्रोत-आधारित विकल्प हैं। स्थानीय उपयुक्तता सत्यापित नहीं हुई है।",
}


@router.post("/guidance.wav")
def guidance_audio(payload: GuidanceAudioRequest, request: Request):
    if request.client is None or request.client.host not in (
        "127.0.0.1", "::1", "testclient"
    ):
        raise HTTPException(403, "Local access only")

    guidance = build_guidance(payload.class_name, "unspecified")
    record = guidance["record"]

    if record is None:
        if payload.action_ids:
            raise HTTPException(422, "No stored actions for this class")
        text = CATALOG[payload.language]["message"]
        scope = "fixed_review_notice"
    else:
        actions = {a["id"]: a for a in record["actions"]}
        if (
            len(payload.action_ids) != len(actions)
            or set(payload.action_ids) != set(actions)
        ):
            raise HTTPException(422, "Action IDs must match the stored record")
        text = INTRO[payload.language] + " " + " ".join(
            actions[action_id][payload.language]
            for action_id in payload.action_ids
        )
        scope = "curated_guidance_not_generated_prose"

    executable = shutil.which("espeak-ng")
    if not executable:
        raise HTTPException(503, "Offline speech engine unavailable")

    try:
        with tempfile.TemporaryDirectory(prefix="agrivision_guidance_") as folder:
            output = Path(folder) / "guidance.wav"
            process = subprocess.run(
                [executable, "-v", payload.language, "-s", "145",
                 "-w", str(output), "--stdin"],
                input=text, text=True, encoding="utf-8",
                capture_output=True, timeout=30, check=False,
            )
            if process.returncode != 0 or not output.is_file():
                raise ValueError("Speech failed")
            if not 44 <= output.stat().st_size <= 2 * 1024 * 1024:
                raise ValueError("Audio exceeds limits")
            data = output.read_bytes()
        if not _valid_wav(data):
            raise ValueError("Invalid WAV")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise HTTPException(503, "Offline guidance speech unavailable")

    return Response(data, media_type="audio/wav", headers={
        "Cache-Control": "no-store",
        "Content-Language": payload.language,
        "X-AgriVision-Audio-Scope": scope,
    })

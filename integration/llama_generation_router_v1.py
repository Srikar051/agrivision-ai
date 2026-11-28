"""Development-only local ExecuTorch generation endpoint."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/internal/llama", tags=["internal-llama"])

EXECUTORCH_ROOT = Path(
    os.environ.get("AGRIVISION_EXECUTORCH_ROOT", str(Path.home() / "agrivision-executorch"))
).expanduser().absolute()
EXECUTORCH_PYTHON = EXECUTORCH_ROOT / ".venv/bin/python"
WORKER = Path(__file__).with_name("llama_worker_v1.py")


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)


@router.post("/generate")
def generate(payload: GenerationRequest, request: Request):
    if os.getenv("AGRIVISION_ENABLE_INTERNAL_LLAMA") != "1":
        raise HTTPException(404, "Experimental endpoint disabled")

    if not request.client or request.client.host not in (
        "127.0.0.1", "::1", "testclient"
    ):
        raise HTTPException(403, "Local access only")

    if not EXECUTORCH_PYTHON.is_file():
        raise HTTPException(503, "ExecuTorch environment unavailable")

    try:
        with tempfile.TemporaryDirectory(prefix="agrivision_llama_") as temp:
            result_file = Path(temp) / "result.json"
            process = subprocess.run(
                [
                    str(EXECUTORCH_PYTHON),
                    str(WORKER),
                    str(result_file),
                ],
                input=json.dumps({"prompt": payload.prompt}),
                text=True,
                capture_output=True,
                timeout=120,
                cwd=str(EXECUTORCH_ROOT),
                env={
                    **os.environ,
                    "PYTHONPATH": str(EXECUTORCH_ROOT),
                    "AGRIVISION_EXECUTORCH_ROOT": str(EXECUTORCH_ROOT),
                    **{
                        key: str(Path(os.environ[key]).expanduser().absolute())
                        for key in ("AGRIVISION_LLAMA_MODEL", "AGRIVISION_LLAMA_TOKENIZER")
                        if key in os.environ
                    },
                },
            )

            if process.returncode != 0 or not result_file.is_file():
                raise HTTPException(
                    503, "Local Llama generation failed"
                )

            result = json.loads(
                result_file.read_text(encoding="utf-8")
            )

        if process.returncode != 0:
            raise HTTPException(
                503, "Local Llama generation failed"
            )



        return {
            "status": "experimental_draft",
            "draft_for_review": result["response"],
            "farmer_advisory_authorized": False,
            "runtime": "ExecuTorch",
        }

    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Local Llama generation timed out")
    except (ValueError, KeyError):
        raise HTTPException(503, "Invalid Llama worker response")

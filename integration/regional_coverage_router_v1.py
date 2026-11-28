"""Fail-closed offline regional evidence coverage endpoint."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from integration.evidence_assessment_router_v1 import (
    DEFAULT_METADATA,
    get_labels,
)

router = APIRouter(
    prefix="/internal/evidence",
    tags=["internal-evidence"],
)

EXECUTORCH_ROOT = Path(
    os.environ.get("AGRIVISION_EXECUTORCH_ROOT", str(Path.home() / "agrivision-executorch"))
).expanduser().absolute()
EXECUTORCH_PYTHON = EXECUTORCH_ROOT / ".venv/bin/python"
WORKER = Path(__file__).with_name(
    "regional_coverage_worker_v1.py"
)


class CoverageRequest(BaseModel):
    region: str = Field(min_length=1, max_length=100)
    class_name: str = Field(min_length=1, max_length=200)


@router.post("/coverage")
def coverage(payload: CoverageRequest, request: Request):
    if request.client is None or request.client.host not in (
        "127.0.0.1",
        "::1",
        "testclient",
    ):
        raise HTTPException(403, "Internal endpoint only")

    metadata_path = Path(
        os.getenv(
            "AGRIVISION_MULTICROP_METADATA",
            str(DEFAULT_METADATA),
        )
    )

    try:
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        labels = get_labels(metadata)

        with tempfile.TemporaryDirectory(
            prefix="agrivision_evidence_"
        ) as temp:
            result_path = Path(temp) / "result.json"

            process = subprocess.run(
                [
                    str(EXECUTORCH_PYTHON),
                    str(WORKER),
                    str(result_path),
                ],
                input=json.dumps({
                    "labels": labels,
                    "region": payload.region,
                    "class_name": payload.class_name,
                }),
                text=True,
                capture_output=True,
                timeout=30,
                cwd=str(EXECUTORCH_ROOT),
                env={
                    **os.environ,
                    "PYTHONPATH": str(EXECUTORCH_ROOT),
                },
            )

            if process.returncode != 0:
                raise RuntimeError("Evidence worker failed")

            if not result_path.is_file():
                raise RuntimeError("Evidence result missing")

            result = json.loads(
                result_path.read_text(encoding="utf-8")
            )

        if (
            result.get("evidence_authenticated") is not False
            or result.get("llama_generation_allowed") is not False
            or result.get("farmer_advisory_authorized") is not False
        ):
            raise RuntimeError("Unsafe evidence authorization")

        return result

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.TimeoutExpired,
    ):
        return {
            "status": "review_required",
            "region": payload.region,
            "class_name": payload.class_name,
            "class_recognized": False,
            "class_coverage": None,
            "evidence_authenticated": False,
            "llama_generation_allowed": False,
            "farmer_advisory_authorized": False,
            "reason": "Regional evidence assessment unavailable.",
        }

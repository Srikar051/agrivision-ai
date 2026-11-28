"""Read-only ExecuTorch artifact readiness endpoint."""

import os
from pathlib import Path

from fastapi import APIRouter

from integration.llama_generation_router_v1 import EXECUTORCH_ROOT

router = APIRouter(prefix="/internal/llama", tags=["internal-llama"])

DEFAULT_MODEL = (
    EXECUTORCH_ROOT
    / "outputs"
    / "llama32_1b_512"
    / "agrivision_llama32_1b_xnnpack_512.pte"
)

DEFAULT_TOKENIZER = (
    EXECUTORCH_ROOT
    / "models"
    / "hf_llama32_1b_instruct"
    / "tokenizer.json"
)


@router.get("/readiness")
def readiness():
    model = Path(
        os.environ.get("AGRIVISION_LLAMA_MODEL", str(DEFAULT_MODEL))
    ).expanduser().absolute()
    tokenizer = Path(
        os.environ.get("AGRIVISION_LLAMA_TOKENIZER", str(DEFAULT_TOKENIZER))
    ).expanduser().absolute()

    model_present = model.is_file()
    tokenizer_present = tokenizer.is_file()

    return {
        "status": (
            "artifacts_present"
            if model_present and tokenizer_present
            else "artifacts_missing"
        ),
        "model_present": model_present,
        "tokenizer_present": tokenizer_present,
        "generation_verified": False,
        "farmer_advisory_authorized": False,
        "note": (
            "Artifact presence does not establish ExecuTorch runtime "
            "compatibility or authorize agricultural advice."
        ),
    }

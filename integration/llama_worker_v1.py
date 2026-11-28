"""Isolated ExecuTorch worker. Never exposes farmer advice."""

import json
import os
import sys
from pathlib import Path

from scripts.agrivision_llama_adapter import AgriVisionLlamaAdapter


def main():
    request = json.load(sys.stdin)

    root = os.environ.get("AGRIVISION_EXECUTORCH_ROOT")
    adapter = AgriVisionLlamaAdapter(project_root=root)
    for attribute, key in (
        ("model_path", "AGRIVISION_LLAMA_MODEL"),
        ("tokenizer_path", "AGRIVISION_LLAMA_TOKENIZER"),
    ):
        if key in os.environ:
            setattr(adapter, attribute, Path(os.environ[key]).expanduser().absolute())

    result = adapter.generate(
        system_message=(
            "You write concise crop-image review notes. "
            "Treat model labels as unverified observations. "
            "Use plain language and stay within the supplied facts. "
            "Request additional photos when confirmation is needed. "
            "Exclude treatment instructions and chemical dosages."
        ),
        user_message=request["prompt"],
        max_new_tokens=96,
    )

    output_path = Path(sys.argv[1])
    output_path.write_text(json.dumps({
        "status": "experimental_draft",
        "response": result["response"],
        "farmer_advisory_authorized": False,
    }), encoding="utf-8")


if __name__ == "__main__":
    main()

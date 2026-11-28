"""Offline questions answered from the localized advisory catalog."""

import json

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from integration.grounded_guidance_v1 import build_guidance
from integration.offline_advisory_context_v1 import matches_followup_context
from integration.llama_generation_router_v1 import GenerationRequest, generate

router = APIRouter()


class FollowupRequest(BaseModel):
    class_name: str = Field(min_length=1, max_length=180)
    region: str = Field(min_length=1, max_length=100)
    language: str = Field(min_length=2, max_length=8)
    question: str = Field(min_length=1, max_length=240)
    followup_context: str = Field(default="", pattern=r"^(?:[a-f0-9]{64})?$")


@router.post("/ask")
def ask(payload: FollowupRequest, request: Request):
    if not request.client or request.client.host not in {"127.0.0.1", "::1", "testclient"}:
        raise HTTPException(403, "Local access only")

    question = payload.question.strip()
    if not question:
        raise HTTPException(422, "Enter a question.")

    if not matches_followup_context(payload.class_name, payload.region, payload.followup_context):
        return {"status": "advisory_context_required", "actions": []}

    guidance = build_guidance(payload.class_name, payload.region)
    record = guidance["record"]
    actions = record["actions"] if record else []
    if not actions or not all(action.get(payload.language) for action in actions):
        return {"status": "localized_reference_unavailable", "actions": []}

    by_id = {action["id"]: action for action in actions}
    options = "\n".join(f"{a['id']}: {a['en']}" for a in actions)
    prompt = (
        'Select the one catalog action that best answers the question. '
        'Return only JSON with key "action_id". '
        'Use "none" if no listed action answers. Do not write new advice.\n'
        f"Finding: {payload.class_name}\n"
        f"Question: {json.dumps(question, ensure_ascii=False)}\n"
        f"Catalog actions:\n{options}"
    )

    selected = None
    if len(prompt) <= 1000:
        try:
            output = generate(GenerationRequest(prompt=prompt), request)
            raw = output.get("draft_for_review")
            if isinstance(raw, str):
                raw = raw.strip()
                if raw.startswith("```"):
                    raw = raw.partition("\n")[2].lstrip()
                choice, _ = json.JSONDecoder().raw_decode(raw)
                if isinstance(choice, dict) and set(choice) == {"action_id"}:
                    action_id = choice["action_id"]
                    # Some runtimes emit ranked IDs instead of a single ID.
                    if (
                        isinstance(action_id, list)
                        and action_id
                        and all(isinstance(item, str) and item in by_id for item in action_id)
                        and len(action_id) == len(set(action_id))
                    ):
                        action_id = action_id[0]
                    if isinstance(action_id, str):
                        selected = by_id.get(action_id)
        except (HTTPException, OSError, ValueError):
            pass

    answer = [selected] if selected else actions
    return {
        "status": "selected_action" if selected else "reference_fallback",
        "runtime": "ExecuTorch" if selected else None,
        "language": payload.language,
        "source_title": record["source_title"],
        "source_url": record["source_url"],
        "condition_confirmed": False,
        "farmer_advisory_authorized": False,
        "actions": [{"id": action["id"], "text": action[payload.language]} for action in answer],
    }

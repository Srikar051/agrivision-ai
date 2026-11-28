"""Constrained Llama action ordering over curated source records."""
import json


def order_actions(guidance, generate, request, request_type):
    record = guidance.get("record")
    if not record:
        return {"status": "no_curated_actions", "runtime": None}

    actions = record["actions"]
    expected = [action["id"] for action in actions]
    facts = [{"id": a["id"], "text": a["en"]} for a in actions]
    prompt = (
        "Task: arrange the supplied crop-management options for presentation. "
        "The diagnosis and local suitability are unconfirmed. "
        "Put a current practical check before future-season planning. "
        "Keep EVERY supplied ID exactly once. Do not invent actions. "
        'Return only JSON: {"action_ids":["first_id","second_id"]}. '
        "Options: " + json.dumps(facts, ensure_ascii=False)
    )
    if len(prompt) > 1000:
        return {"status": "fallback_prompt_limit", "runtime": None}

    try:
        result = generate(request_type(prompt=prompt), request)
    except Exception:
        return {"status": "fallback_generation_unavailable", "runtime": "ExecuTorch"}

    raw = result.get("draft_for_review")
    try:
        if not isinstance(raw, str):
            raise ValueError("Missing text")
        # Accept a leading JSON object despite trailing model chatter.
        # Any additional decodable object must agree with the first.
        decoder = json.JSONDecoder()
        cleaned = raw.strip()
        parsed, end = decoder.raw_decode(cleaned)
        trailing = cleaned[end:]
        for position, character in enumerate(trailing):
            if character != "{":
                continue
            try:
                repeated, _ = decoder.raw_decode(trailing[position:])
            except ValueError:
                continue
            if repeated != parsed:
                raise ValueError("Conflicting additional JSON object")
        if not isinstance(parsed, dict) or set(parsed) != {"action_ids"}:
            raise ValueError("Unexpected keys")
        ids = parsed["action_ids"]
        if (
            not isinstance(ids, list)
            or not all(isinstance(x, str) for x in ids)
            or len(ids) != len(expected)
            or set(ids) != set(expected)
        ):
            raise ValueError("IDs must be an exact permutation")

        by_id = {action["id"]: action for action in actions}
        record["actions"] = [by_id[action_id] for action_id in ids]
        return {
            "status": "validated_action_order",
            "runtime": "ExecuTorch",
            "selected_action_ids": ids,
            "output_scope": "ordering_only_no_new_recommendations",
        }
    except (ValueError, TypeError, KeyError):
        return {
            "status": "fallback_invalid_model_output",
            "runtime": "ExecuTorch",
            "output_scope": "original_curated_order_retained",
        }

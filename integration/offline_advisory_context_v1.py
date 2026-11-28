"""Issue and verify a follow-up token for an eligible offline photo advisory."""

import hashlib
import hmac
import json
import secrets

_KEY = secrets.token_bytes(32)


def issue_followup_context(class_name: str, region: str) -> str:
    message = json.dumps([class_name, region], ensure_ascii=False).encode("utf-8")
    return hmac.new(_KEY, message, hashlib.sha256).hexdigest()


def matches_followup_context(class_name: str, region: str, token: str) -> bool:
    return bool(token) and hmac.compare_digest(token, issue_followup_context(class_name, region))

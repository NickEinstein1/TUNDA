"""Tracing and structured logging utilities."""

import json
import uuid
from typing import Any, Dict

_SENSITIVE_FIELDS = {
    "text",
    "user_text",
    "transcript",
    "response",
    "response_text",
    "assistant_response",
    "passphrase",
    "secret",
    "key",
    "audio_b64",
}


def new_trace_id() -> str:
    return uuid.uuid4().hex


def log_event(logger, event: str, trace_id: str, **fields: Dict[str, Any]):
    sanitized: Dict[str, Any] = {}
    for k, v in fields.items():
        if k in _SENSITIVE_FIELDS:
            if isinstance(v, str):
                sanitized[f"{k}_chars"] = len(v)
            else:
                sanitized[k] = "[redacted]"
        else:
            sanitized[k] = v
    payload = {"event": event, "trace_id": trace_id, **sanitized}
    logger.info(json.dumps(payload, ensure_ascii=False))

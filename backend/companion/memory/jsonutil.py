"""Reading the JSON object an LLM was asked to return."""
from __future__ import annotations

import json


class BadReply(ValueError):
    """The model did not return the JSON that was asked for."""


def parse_object(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    try:
        obj = json.loads(text[start:end + 1]) if start >= 0 else None
    except json.JSONDecodeError:
        obj = None
    if not isinstance(obj, dict):
        raise BadReply(f"no JSON object in the reply: {text[:120]!r}")
    return obj

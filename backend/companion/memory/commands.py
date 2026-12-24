"""Recognise "remember this" / "forget that" said in the conversation."""
from __future__ import annotations

import re

_REMEMBER = re.compile(
    r"覚えて(?:おいて|おいてね|おいてほしい|てね|てて|ね(?![え])|ください|くれる?[？?]?$|ほしい)|覚えといて|"
    r"(?:これ|それ|このこと|そのこと)(?:は|を)?覚えて(?![るた])|"
    r"\b(?:please\s+)?remember\s+(?:this|that)\b|\bremember this for me\b|\bdon't forget (?:that|this)\b", re.I)
# "do you remember that ...?" asks, it does not tell
_ASKING = re.compile(r"\b(?:do|did|can|could) you (?:still )?remember\b|覚えてる[？?]|覚えていますか", re.I)

_FORGET = re.compile(
    r"忘れて(?:ね|よ|ほしい|ください|くれ(?:る|ない)?)?(?=$|[。．.!！?？、\s])|忘れといて|"
    r"\b(?:please\s+)?forget\s+(?:that|this|it|what i (?:just )?said|about\b)", re.I)
# "I forgot", "don't forget", "忘れてた" and friends are not requests to delete
_NOT_FORGET = re.compile(r"\b(?:i|we|you|he|she|they) forget\b|\b(?:don't|never|not to) forget\b|"
                         r"忘れてた|忘れていた|忘れてない", re.I)


def command_of(text: str) -> str | None:
    """'remember', 'forget' or None."""
    t = text.strip()
    if _FORGET.search(t) and not _NOT_FORGET.search(t):
        return "forget"
    if _REMEMBER.search(t) and not _ASKING.search(t):
        return "remember"
    return None

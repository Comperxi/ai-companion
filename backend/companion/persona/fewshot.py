"""Pick a few dynamic examples similar to the user's message.

Cheap character-bigram Jaccard similarity: no model, < 1 ms for a few hundred examples.
Only examples in the reply language and not already in the core block are considered.
"""
from __future__ import annotations

import re

from .loader import Example, Persona

_STRIP = re.compile(r"[\s、。，．,.!?！？…・「」『』\"'()（）]+")


def _grams(text: str) -> set[str]:
    t = _STRIP.sub("", text.lower())
    if len(t) < 2:
        return {t} if t else set()
    return {t[i:i + 2] for i in range(len(t) - 1)}


_STOP = {"i'm", "you", "you're", "it's", "don't", "the", "and", "are", "what", "that", "this", "with", "have",
         "was", "for", "about", "your", "really", "just", "today", "can", "been", "did", "not", "now", "too"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if len(w) > 2 and w not in _STOP}


def similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if wa and wb:  # English: content-word overlap; bigrams match too much noise ("today" ~ "hard today")
        return len(wa & wb) / len(wa | wb)
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def select_examples(persona: Persona, user_text: str, lang: str, k: int = 2,
                    min_score: float = 0.12) -> list[Example]:
    pool = [e for e in persona.examples_for(lang) if not e.core]
    scored = sorted(((similarity(user_text, e.user), e) for e in pool), key=lambda x: -x[0])
    return [e for s, e in scored[:k] if s >= min_score]

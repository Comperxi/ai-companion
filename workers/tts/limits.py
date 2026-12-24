"""Upper bound for one synthesis, from the length of the text.

Without a cap the model can fail to stop and keep producing murmur for minutes (seen once: 151.8 s for a
short sentence). Speech runs at roughly 2-4 codec steps (12.5 per second) per Japanese / Chinese character
and up to about 4.5 per English character with the current voice; the cap leaves about twice that.
"""

MIN_TOKENS = 150      # 12 s: room for very short lines spoken slowly
MAX_TOKENS = 2048     # the library default


def max_new_tokens(text: str, language: str) -> int:
    per_char = 6 if language in ("en", "English") else 8
    return min(MAX_TOKENS, max(MIN_TOKENS, 40 + per_char * len(text)))

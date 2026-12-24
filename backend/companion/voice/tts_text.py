"""Last-moment rewrites of a phrase before it is read aloud. The displayed and stored text is untouched."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

# With the current reference voice "Mm" is misread ("um-um", "imumu"); "Hmm" is read correctly.
# "5 mm" stays a length.
_MM = re.compile(r"(?<!\d)(?<!\d )\b[Mm]m+\b")


def load_readings(path: str | Path | None) -> dict[str, dict[str, str]]:
    """The user's reading dictionary {lang: {written: read as}}; empty if there is no file."""
    if not path or not Path(path).is_file():
        return {}
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {lang: {str(k): str(v) for k, v in (words or {}).items() if k} for lang, words in raw.items()}


def apply_readings(text: str, words: dict[str, str]) -> str:
    """Replace every listed word; longer entries win, and Latin words only match as whole words."""
    if not words:
        return text
    parts = []
    for written in sorted(words, key=len, reverse=True):
        p = re.escape(written)
        if re.match(r"[A-Za-z0-9]", written):
            p = r"(?<![A-Za-z0-9])" + p
        if re.search(r"[A-Za-z0-9]$", written):
            p += r"(?![A-Za-z0-9])"
        parts.append(p)
    lookup = {k.lower(): v for k, v in words.items()}
    return re.sub("|".join(parts), lambda m: lookup[m.group(0).lower()], text, flags=re.I)


# A drawn-out "～" ("だよ～"): the voice cannot read it. Between numbers it means a range.
_WAVE = re.compile(r"[～〜~]+")
_RANGE = re.compile(r"(?<=\d)\s*[～〜~]\s*(?=\d)")
_RANGE_WORD = {"ja": "から", "en": " to ", "zh": "到"}
_KANA_END = re.compile(r"[ぁ-ゖァ-ヺ]$")

# Net-slang laughter typed as a whole reply: spoken as a short laugh instead of being read letter by letter.
_NET_LAUGH = re.compile(r"(?:草+|[wｗ]+|笑+|乐+|6+|lol|lmao)", re.I)
_LAUGH = {"ja": "ふふっ。", "en": "Haha.", "zh": "哈哈。"}


def _no_waves(text: str, lang: str) -> str:
    text = _RANGE.sub(_RANGE_WORD.get(lang, " "), text)

    def replace(m: re.Match) -> str:
        # Japanese: a long vowel after kana; everywhere else it is just dropped
        return "ー" if lang == "ja" and _KANA_END.search(m.string[:m.start()]) else ""

    return _WAVE.sub(replace, text)


def prepare_for_tts(text: str, lang: str, readings: dict[str, dict[str, str]] | None = None) -> str:
    if lang in _LAUGH and _NET_LAUGH.fullmatch(text.strip(" 。．.!！?？…、，,")):
        text = _LAUGH[lang]
    text = _no_waves(text, lang)
    if lang == "en":
        text = _MM.sub(lambda m: "Hmm" if m.group(0)[0] == "M" else "hmm", text)
    return apply_readings(text, (readings or {}).get(lang, {}))

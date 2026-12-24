"""Reply-language control.

Rules (character spec 11章「言語制御」):
- Default: reply in the language of the user's *current* message (not the history or the persona files).
- An explicit request ("英語で話して", "speak Japanese", "用中文说") overrides that and stays in effect
  until the user asks for another language or to follow their language again.
- Messages with no usable letters ("…", "www", "123") keep the previous language.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LANG_NAMES = {"ja": "Japanese", "en": "English", "zh": "Chinese"}

_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
# Chinese-only characters/particles that never appear in Japanese text
# Simplified-only characters / Chinese particles. Avoid ones common in Japanese kanji words (了解, 目的, 他人, 会議...).
_ZH_HINT = re.compile(r"[们这么吗呢吧啊呀嘛哦我你她它说话还给让过对时为么]")

_LANG_WORDS = {
    "ja": r"(?:日本語|japanese|日语|日文)",
    "en": r"(?:英語|english|英语|英文)",
    "zh": r"(?:中国語|中文|chinese|mandarin|汉语|普通话)",
}
_EXPLICIT = [
    # Japanese: 英語で話して / 日本語で答えて / 中国語でお願い
    r"{w}で(?:話|はな|喋|しゃべ|答|こた|返|お願い|おねがい|いい|会話|やり取り)",
    # English: speak/talk/reply/answer (to me) in English, switch to English, let's speak English
    r"(?:speak|talk|reply|answer|respond|chat|switch)\s+(?:to\s+me\s+)?(?:in\s+|to\s+)?{w}",
    r"in\s+{w}\s*,?\s*please",
    # Chinese: 用中文说 / 说英语 / 用日语回答
    r"用{w}",
    r"(?:说|讲){w}",
]
_FOLLOW = re.compile(
    r"(?:言語|ことば|言葉)を?(?:私|僕|俺|自分)?に?合わせて|reply in (?:my|whatever) language|"
    r"match my language|跟我用一样的语言", re.I)


def detect_lang(text: str) -> str | None:
    """Script-based guess for one message: 'ja' | 'en' | 'zh' | None (undecidable)."""
    if _KANA.search(text):
        return "ja"
    if re.fullmatch(r"[\swWｗ笑草!！?？.。…]*", text):  # "www" / "笑" = Japanese laughter, not a language switch
        return None
    han = len(_HAN.findall(text))
    latin = len(_LATIN.findall(text))
    if han and han >= latin:
        # Kanji-only text: short ones ("元気？", "了解") are ambiguous between ja and zh.
        if _ZH_HINT.search(text) or han >= 4:
            return "zh"
        return None
    if latin >= 2:
        return "en"
    return None


def explicit_request(text: str) -> str | None:
    t = text.lower()
    for lang, w in _LANG_WORDS.items():
        for pat in _EXPLICIT:
            if re.search(pat.format(w=w), t, re.I):
                return lang
    return None


@dataclass
class LanguageState:
    forced: str | None = None
    last: str = "ja"
    allowed: tuple[str, ...] = ("ja", "en", "zh")   # replies are only ever given in these

    def resolve(self, user_text: str) -> str:
        """Decide the reply language for this turn and update state."""
        if _FOLLOW.search(user_text):
            self.forced = None
        req = explicit_request(user_text)
        if req in self.allowed:
            self.forced = req
        detected = detect_lang(user_text)
        if detected and detected not in self.allowed:
            # Chinese switched off: kanji-only text without Chinese-only characters is read as Japanese,
            # real Chinese keeps the previous language
            japanese = detected == "zh" and "ja" in self.allowed and not _ZH_HINT.search(user_text)
            detected = "ja" if japanese else None
        if detected:
            self.last = detected
        return self.forced or self.last

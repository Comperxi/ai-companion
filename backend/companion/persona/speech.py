"""Turn LLM output into display text and TTS text (character spec 11章「TTSとの連携」).

- display: strip labels / *actions* / markdown / emoji, keep ellipses (they read fine on screen)
- speech : additionally turn ellipses into pauses, pull out [tags] as emotion info, collapse
           repeated punctuation so TTS does not produce odd sounds

SpeechStream wraps the streaming path: feed LLM deltas, get speakable phrases (via PhraseSplitter)
with *action* spans removed even when they cross chunk boundaries.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from ..llm.phrase_splitter import PhraseSplitter

_LABEL = re.compile(r"^\s*(?:You|Character|Assistant|AI|Her|She|キャラ(?:クター)?|彼女|私)\s*[:：]\s*", re.I | re.M)
_ACTION = re.compile(r"\*([^*\n]{0,80})\*")
_VERB_S = re.compile(r"^[A-Z][a-z]+(?:s|ed|ing)\b")


def _is_title(span: str) -> bool:
    """*The Remains of the Day* and *Piranesi* are titles to keep; *sighs* / *Smiles softly* are stage
    directions to drop (lower case, or starting like a verb)."""
    return span[:1].isupper() and not _VERB_S.match(span.strip())


def _action_sub(m: re.Match) -> str:
    return m.group(1) if _is_title(m.group(1)) else ""


# the start of a line that may still turn into a list marker, heading or speaker label, which cleanup removes
_LINE_START = re.compile(r"[ \t]*(?:[-*•#]+[ \t]*)?[A-Za-zぁ-ヿ一-鿿]{0,12}[ \t]*")
_REWRITE_LIMIT = 40      # how far back a change in the cleaned text is still passed on again
_STARS = re.compile(r"^[ \t]*\*[ \t]+|\*\*", re.M)
_MD = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*•]\s+)", re.M)
# a "?" after an English word is part of the tag too: the model writes "[soft?]" when unsure of one
_TAG = re.compile(r"[\[【<]\s*(?:emotion\s*[:=]\s*)?([a-zA-Z_぀-ヿ一-鿿]{1,16})\s*(?:(?<=[a-zA-Z_ ])[?？]\s*)?[\]】>]")
MOODS = ("happy", "angry", "sad", "relaxed", "surprised", "neutral")
# words the model sometimes uses instead (seen in the evaluation), mapped to a face the model has
_MOOD_ALIASES = {"concerned": "sad", "worried": "sad", "gentle": "relaxed", "sleepy": "relaxed",
                 "embarrassed": "happy", "shy": "happy", "excited": "happy", "flustered": "surprised",
                 "annoyed": "angry", "sulky": "angry", "soft": "relaxed", "softly": "relaxed",
                 "softened": "relaxed"}
_MOOD = re.compile(r"[\[【]\s*(?:emotion\s*[:=]\s*)?(" + "|".join((*MOODS, *_MOOD_ALIASES)) + r")\s*[\]】]",
                   re.I)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")
_ELLIPSIS = re.compile(r"(?:…+|‥+|\.{3,}|・{3,})")
_REPEAT = re.compile(r"([!?！？。、,.])\1+")


def find_mood(text: str) -> str | None:
    """The first mood tag ("[happy]") in the text. The tags are for the face: never shown, read or stored."""
    m = _MOOD.search(text)
    if not m:
        return None
    word = m.group(1).lower()
    return _MOOD_ALIASES.get(word, word)


def strip_leading_mood(text: str) -> str:
    match = _MOOD.match(text.lstrip())
    return text.lstrip()[match.end():].lstrip() if match else text


def clean_display(text: str) -> str:
    t = _LABEL.sub("", text)
    t = _STARS.sub("", t)                    # list bullets and bold first: they are not *actions*
    t = _ACTION.sub(_action_sub, t)
    t = _MD.sub("", t)
    t = _TAG.sub("", t)
    t = _EMOJI.sub("", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def _is_cjk(c: str) -> bool:
    return "぀" <= c <= "ヿ" or "一" <= c <= "鿿" or c in "ー々"


def _ellipsis_to_pause(t: str) -> str:
    out = []
    pos = 0
    for m in _ELLIPSIS.finditer(t):
        out.append(t[pos:m.start()])
        before = "".join(out).rstrip()
        after = t[m.end():]
        nxt = after.lstrip()[:1]
        prev = before[-1:] if before else ""
        if not before or prev in "。、.!?！？,，" or not nxt or nxt in "。、.!?！？,，」』)）":
            rep = ""                                   # leading / trailing / next to punctuation: drop
        elif _is_cjk(prev) or _is_cjk(nxt):
            rep = "、"
        elif nxt.isupper() and not re.match(r"I\b", after.lstrip()):
            rep = ". "
        else:
            rep = ", "
        out.append(rep)
        pos = m.end()
        if rep.endswith(" "):
            pos += len(after) - len(after.lstrip())    # swallow the original space
    out.append(t[pos:])
    return "".join(out)


@dataclass
class SpeechText:
    text: str
    tags: list[str] = field(default_factory=list)


def to_speech(text: str) -> SpeechText:
    tags = _TAG.findall(text)
    t = clean_display(text)
    t = _ellipsis_to_pause(t)
    t = _REPEAT.sub(r"\1", t)
    t = re.sub(r"[「」『』\"“”]", "", t)
    t = re.sub(r"\s+", " ", t).strip(" 、,")
    return SpeechText(t, tags)


class DisplayStream:
    """Streaming version of clean_display: LLM deltas in -> text that is safe to print out."""

    def __init__(self) -> None:
        self.raw = ""
        self.shown = ""

    def _safe_part(self) -> str:
        """The raw text without a still-open *action* / [tag] / possible speaker label at its end."""
        t = self.raw
        marks = _STARS.sub(lambda m: " " * len(m.group()), t)           # same positions, actions only
        i = marks.rfind("*")
        if marks.count("*") % 2 and len(t) - i <= 81 and "\n" not in t[i:]:    # longer: not an *action*
            t = t[:i]
        i = max(t.rfind("["), t.rfind("【"))
        if i >= 0 and i > max(t.rfind("]"), t.rfind("】")) and len(t) - i <= 24:
            t = t[:i]
        start = t.rfind("\n") + 1
        if _LINE_START.fullmatch(t[start:]):
            t = t[:start]                       # "You:", "彼女：" or "- " are only recognised once complete
        return t

    def _advance(self, cleaned: str) -> str:
        start = len(self.shown)
        if not cleaned.startswith(self.shown):
            # Cleanup changed text already passed on. Carry on from where the two differ: waiting for them to
            # agree again would silence the rest of the reply.
            same = len(os.path.commonprefix([cleaned, self.shown]))
            if start - same <= _REWRITE_LIMIT:
                start = same
        if len(cleaned) <= start:
            return ""
        piece, self.shown = cleaned[start:], cleaned
        return piece

    def feed(self, delta: str) -> str:
        self.raw += delta
        return self._advance(clean_display(self._safe_part()))

    def flush(self) -> str:
        return self._advance(clean_display(self.raw))

    @property
    def text(self) -> str:
        return clean_display(self.raw)


class SpeechStream:
    """Streaming: LLM deltas in -> speakable phrases out (actions removed, ellipses as pauses)."""

    def __init__(self, splitter: PhraseSplitter | None = None) -> None:
        self.splitter = splitter or PhraseSplitter()
        self._in_action = False
        self._span = ""
        self.tags: list[str] = []

    def _filter(self, delta: str) -> str:
        out = []
        for c in delta:
            if self._in_action:
                if c == "*":                                   # span closed: keep it only if it is a title
                    if _is_title(self._span):
                        out.append(self._span)
                    self._in_action, self._span = False, ""
                elif c == "\n" or len(self._span) >= 80:       # not a *...* span after all: drop it
                    self._in_action, self._span = False, ""
                    if c == "\n":
                        out.append(c)
                else:
                    self._span += c
            elif c == "*":
                self._in_action, self._span = True, ""
            else:
                out.append(c)
        return "".join(out)

    def _emit(self, phrases: list[str]) -> list[str]:
        res = []
        for p in phrases:
            s = to_speech(p)
            self.tags += s.tags
            if s.text and re.search(r"\w", s.text):
                res.append(s.text)
        return res

    def feed(self, delta: str) -> list[str]:
        return self._emit(self.splitter.feed(self._filter(delta)))

    def flush(self) -> list[str]:
        return self._emit(self.splitter.flush())

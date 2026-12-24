"""Split a streaming LLM response into chunks for TTS.

Policy (spec 5章-2):
  * The FIRST chunk is emitted eagerly: at a sentence end OR a soft break
    (、，, etc.) once it is long enough, so TTS can start as early as possible.
  * Later chunks are emitted at sentence ends only, which keeps prosody natural.
  * A chunk that grows past ``max_units`` is force-split at the last soft break
    (or hard-cut) so TTS latency never explodes on run-on sentences.

Length is measured in "units": 1 CJK/kana character = 1 unit, 1 Latin word = 2
units (roughly equal speaking time).
"""
from __future__ import annotations

import re

_HARD_END = set("。！？!?…\n")
_SOFT = set("、，,；;：:")
_CLOSERS = set("」』）)】]\"'”’")
_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿豈-﫿가-힯]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")


def units(text: str) -> int:
    return len(_CJK_RE.findall(text)) + 2 * len(_WORD_RE.findall(text))


class PhraseSplitter:
    def __init__(self, first_min_units: int = 6, min_units: int = 4, max_units: int = 80):
        self.first_min_units = first_min_units
        self.min_units = min_units
        self.max_units = max_units
        self._buf = ""
        self._emitted = 0

    @property
    def emitted_count(self) -> int:
        return self._emitted

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk, self._buf = self._buf[:cut], self._buf[cut:]
            chunk = chunk.strip()
            if chunk:
                out.append(chunk)
                self._emitted += 1
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        if rest:
            self._emitted += 1
            return [rest]
        return []

    # ------------------------------------------------------------------
    def _boundary_end(self, i: int) -> int | None:
        """If position i is a boundary char, return the cut index (after any
        closing quotes/brackets). None if undecidable yet or not a boundary."""
        buf = self._buf
        j = i + 1
        while j < len(buf) and (buf[j] in _CLOSERS or buf[j] in "。！？!?…."):
            j += 1
        return j

    def _find_cut(self) -> int | None:
        buf = self._buf
        first = self._emitted == 0
        need = self.first_min_units if first else self.min_units
        last_soft: int | None = None
        for i, ch in enumerate(buf):
            is_hard = ch in _HARD_END
            if ch == ".":
                # "3.14" / "e.g." mid-stream: need the next char to decide.
                if i + 1 >= len(buf):
                    return None
                is_hard = buf[i + 1].isspace()
            if is_hard:
                j = self._boundary_end(i)
                if j >= len(buf) and ch != "\n":
                    # A closer ("」") or another "!?" may still follow; one more
                    # token decides (costs ~1 token of latency, or flush() at end).
                    return None
                if units(buf[:j]) >= need:
                    return j
                # too short (e.g. "あ。") -> merge with what follows
                continue
            if ch in _SOFT:
                j = self._boundary_end(i)
                last_soft = j
                if first and units(buf[:j]) >= need:
                    return j
            if units(buf[: i + 1]) >= self.max_units:
                return last_soft if last_soft else i + 1
        return None

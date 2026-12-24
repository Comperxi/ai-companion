"""A reply's later phrases continue from the voice of its first one.

Every phrase is synthesised on its own. Read from the same reference each time, a later phrase can come out
sounding like another voice (reported by the user). Given the audio of the first phrase as the reference for the
rest, they stay somewhat closer (measured in docs/phase5.md; not a complete cure).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

SILENCE_S = 0.5      # appended, as the library does for a reference file, so the last sound does not run on
MIN_S = 0.5          # shorter: too little to take a voice from
MAX_S = 15.0         # longer: every later phrase would have to carry it in its prompt
STEPS_PER_S = 12.5   # codec steps per second of speech


class CarriedVoice:
    """Holds one reply's voice at a time: there is one conversation."""

    def __init__(self, make_prompt: Callable[[np.ndarray, int, str], Any]) -> None:
        self._make_prompt = make_prompt          # (audio, sample rate, its text) -> the model's voice prompt
        self._forget()

    def _forget(self) -> None:
        self._key: tuple[str, str] | None = None
        self._text = ""
        self._audio = np.zeros(0, np.float32)
        self._rate = 0
        self._prompt: Any = None

    def reference(self, reply: str | None, language: str) -> dict | None:
        """The arguments that make the model continue from this reply's voice; None if it has none yet."""
        if not reply or self._key != (reply, language):
            return None
        if self._prompt is None:                 # made only when a second phrase actually comes
            silence = np.zeros(int(SILENCE_S * self._rate), np.float32)
            try:
                self._prompt = self._make_prompt(np.concatenate([self._audio, silence]), self._rate, self._text)
            except Exception as e:               # the phrase is still read, with the usual reference
                print(f"[tts] could not carry the voice over: {type(e).__name__}: {e}", flush=True)
                self._forget()
                return None
        return {"voice_clone_prompt": self._prompt, "ref_text": self._text}

    def keep(self, reply: str | None, language: str, text: str, audio: np.ndarray, sample_rate: int,
             max_new_tokens: int) -> None:
        """Remember a completely synthesised phrase as its reply's voice, unless the reply has one."""
        if not reply or self._key == (reply, language):
            return
        # close to the limit means the model did not stop by itself: that audio must not be passed on
        longest = min(MAX_S, 0.95 * max_new_tokens / STEPS_PER_S)
        if not MIN_S <= len(audio) / sample_rate <= longest:
            return
        self._key = (reply, language)
        self._text, self._audio, self._rate, self._prompt = text, audio, sample_rate, None

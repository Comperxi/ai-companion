"""Microphone frames in, turns out - while earlier turns are still being answered.

Turns run in their own thread so that listening goes on:
- before any of the reply is audible, more speech cancels the turn and joins the two pieces into one
  (a pause in the middle of a sentence no longer splits it);
- while the reply is playing, speech stops it (barge-in) only if barge_in is on. Without echo cancellation
  that is safe with headphones only.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from .pipeline import VoicePipeline, VoiceTurn
from .vad import Segmenter, Utterance


class _Running:
    def __init__(self, utterance: Utterance | None) -> None:
        self.utterance = utterance                   # None: a typed turn
        self.keep = False                            # cancelled on purpose: the user's words stand
        self.cancel = threading.Event()
        self.speaking = False
        self.turn: VoiceTurn | None = None
        self.error: Exception | None = None
        self.thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        return not self.thread.is_alive()


class VoiceLoop:
    def __init__(self, pipeline: VoicePipeline, segmenter: Segmenter, *, merge_resumed: bool = True,
                 barge_in: bool = False, barge_min_ms: int = 250, tail_mute_ms: int = 200,
                 barge_threshold: float | None = None, barge_ready: Callable[[], bool] = lambda: True,
                 on_user: Callable[[str], None] = lambda t: None,
                 on_reply: Callable[[str], None] = lambda t: None,
                 on_turn: Callable[[VoiceTurn | None, Exception | None], None] = lambda t, e: None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.pipeline = pipeline
        self.segmenter = segmenter
        self.merge_resumed = merge_resumed
        self.barge_in = barge_in
        self.barge_min_ms = barge_min_ms
        self.barge_threshold = barge_threshold       # stricter VAD while the reply is audible (echo)
        self.barge_ready = barge_ready               # e.g. False until the echo canceller has adapted
        self._threshold = segmenter.threshold
        self.tail_mute_s = tail_mute_ms / 1000
        self.on_user, self.on_reply, self.on_turn = on_user, on_reply, on_turn
        self.clock = clock
        self.interrupted_at: float | None = None     # when the last interruption was decided
        self._current: _Running | None = None
        self._queued: Utterance | None = None        # finished while the cancelled turn was still closing
        self._carry: np.ndarray | None = None        # audio of a cancelled turn, to be joined with what follows
        self._texts: list[tuple[str, bool]] = []     # typed messages waiting for their turn
        self._mute_until = float("-inf")
        self._deaf = False                           # frames are being ignored while the reply plays

    @property
    def busy(self) -> bool:
        return self._current is not None

    @property
    def active(self) -> bool:
        """The user is talking or a turn is being answered."""
        return self.busy or self.segmenter.speaking or self._queued is not None or bool(self._texts)

    def feed(self, frame: np.ndarray, t: float) -> None:
        self._collect()
        if t < self._mute_until:
            return
        running = self._current
        echo = bool(running and running.speaking and not running.cancel.is_set())
        self.segmenter.threshold = (self.barge_threshold or self._threshold) if echo else self._threshold
        if running is None:
            utterance = self.segmenter.feed(frame, t)
            self.pipeline.listening(self.segmenter, self._carry)
            if utterance:
                self._start(self._joined(utterance))
            return
        if running.speaking:
            listen = self.barge_in and self.barge_ready()
        else:
            listen = self.merge_resumed or self.barge_in
        if not (listen or running.cancel.is_set()):
            if not self._deaf:                       # forget a sound that began before the reply did
                self.segmenter.reset()
                self._deaf = True
            return
        utterance = self.segmenter.feed(frame, t)
        if not running.cancel.is_set() and (
                utterance or self.segmenter.speaking and self.segmenter.voiced_ms >= self.barge_min_ms):
            self.interrupted_at = self.clock()
            if self.merge_resumed and not running.speaking and running.utterance:
                # nothing heard yet: the same turn goes on
                self._carry = running.utterance.audio
                self.pipeline.discard_early()
            running.cancel.set()
        if running.cancel.is_set():
            self.pipeline.listening(self.segmenter, self._carry)
        if utterance:
            self._queued = utterance if self._queued is None else self._concat(self._queued.audio, utterance)

    def submit_text(self, text: str, speak: bool = True) -> None:
        """A typed message. It ends whatever is being answered, which stays as far as it got."""
        self._texts.append((text, speak))
        self.interrupt()

    def interrupt(self) -> None:
        """Stop the current reply (a button, or something typed)."""
        if self._current and not self._current.cancel.is_set():
            self._current.keep = True
            self.interrupted_at = self.clock()
            self._current.cancel.set()
        else:
            self._collect()

    @property
    def speaking(self) -> bool:
        return bool(self._current and self._current.speaking and not self._current.cancel.is_set())

    def poll(self) -> None:
        """Call when no frame arrived, so finished turns are still dealt with."""
        self._collect()

    def wait(self, timeout: float = 60.0) -> None:
        end = time.monotonic() + timeout
        while self._current or self._queued or self._texts:
            if time.monotonic() > end:
                raise TimeoutError("the turn did not finish")
            self._collect()
            time.sleep(0.005)

    def close(self) -> None:
        self._queued = self._carry = None
        self._texts.clear()
        if self._current:
            self._current.keep = True
            self._current.cancel.set()
            self._current.thread.join(timeout=5)
            self._current = None

    def reset(self) -> None:
        """Forget half-heard audio (e.g. after the microphone was reopened)."""
        self.segmenter.reset()
        self.pipeline.discard_early()
        self._carry = None

    # ------------------------------------------------------------------------------------------------
    def _joined(self, utterance: Utterance) -> Utterance:
        carry, self._carry = self._carry, None
        return utterance if carry is None else self._concat(carry, utterance)

    @staticmethod
    def _concat(before: np.ndarray, utterance: Utterance) -> Utterance:
        return Utterance(np.concatenate([before, utterance.audio]), utterance.end_time, utterance.speech_ms,
                         len(before) + utterance.prefix_len)

    def _start(self, utterance: Utterance | None, text: str = "", speak: bool = True) -> None:
        running = _Running(utterance)

        def audio_started() -> None:
            running.speaking = True

        def work() -> None:
            try:
                if utterance is None:
                    self.on_user(text)
                    running.turn = self.pipeline.reply_to(text, speak=speak, on_reply=self.on_reply,
                                                          cancel=running.cancel, on_audio=audio_started)
                else:
                    running.turn = self.pipeline.handle(
                        utterance, on_user=self.on_user, on_reply=self.on_reply, cancel=running.cancel,
                        on_audio=audio_started, keep_unheard=lambda: running.keep)
            except Exception as e:                   # e.g. a worker stopped answering
                running.error = e

        running.thread = threading.Thread(target=work, daemon=True)
        self._current, self._deaf = running, False
        running.thread.start()

    def _collect(self) -> None:
        running = self._current
        if running is None:
            if self._texts:
                text, speak = self._texts.pop(0)
                self._start(None, text, speak)
            return
        if not running.done:
            return
        self._current = None
        if running.turn and running.turn.heard:
            self._carry = None                       # something was heard after all: do not join the two
        elif running.turn and running.turn.interrupted and self.merge_resumed and running.utterance \
                and not running.keep:
            self._carry = running.utterance.audio
        else:
            self._carry = None
        if running.speaking and not running.cancel.is_set() and not self.barge_in:
            self._mute_until = self.clock() + self.tail_mute_s     # let the speaker's tail die away
            self.segmenter.reset()
        self.on_turn(running.turn, running.error)
        if self._texts:
            text, speak = self._texts.pop(0)
            self._start(None, text, speak)
        elif self._queued:
            queued, self._queued = self._queued, None
            self._start(self._joined(queued))

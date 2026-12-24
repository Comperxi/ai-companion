"""One spoken turn: ASR -> conversation engine -> phrase by phrase into TTS -> playback, with timings.

Three things run side by side: the LLM reply is cut into phrases, a fetch thread turns phrases into audio,
and a play thread sends the audio to the speaker. The play thread never waits long for anything, so a turn
can be cancelled (barge-in, or the user going on talking) within a few tens of milliseconds.

With speculation on, recognition and the LLM request start at a short pause, before the turn is known to be
over; both are thrown away if the user says more.

All times are measured from the end of the user's speech, so first_audio_ms is the number the spec calls the
response delay.
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..chat import ChatEngine, TurnResult
from ..chat.draft import Draft
from ..persona import SpeechStream
from .effects import effects
from .tts_text import prepare_for_tts
from .vad import SAMPLE_RATE, Segmenter, Utterance

# what Whisper tends to "hear" in silence or noise
_HALLUCINATIONS = {"ご視聴ありがとうございました", "ご清聴ありがとうございました", "thank you for watching",
                   "thanks for watching", "you"}


LLM_WAIT_PING_S = 0.2
_POLL_S = 0.01


def is_noise(text: str) -> bool:
    t = text.strip().strip("。．.!！?？ ").lower()
    return not any(c.isalnum() for c in t) or t in _HALLUCINATIONS


def heard_text(phrases: list[str], lang: str) -> str:
    """What the user heard of an interrupted reply: the phrases that started playing."""
    if not phrases:
        return ""
    return ("" if lang in ("ja", "zh") else " ").join(phrases).rstrip("。、.,!?！？ ") + "…"


@dataclass
class VoiceTurn:
    user_text: str
    lang: str
    reply: str = ""
    error: str | None = None
    interrupted: bool = False
    heard: bool = True                              # False: cancelled before any of the reply was played
    retracted: bool = False                         # removed from the history as if it never happened
    timings: dict = field(default_factory=dict)     # ms after the end of the user's speech


@dataclass
class _Early:
    """Work started at a pause: recognition and, if allowed, the reply."""
    end_time: float
    prefix_len: int
    stale: threading.Event = field(default_factory=threading.Event)
    future: Future | None = None


class VoicePipeline:
    def __init__(self, engine: ChatEngine, asr, tts, speaker, languages: tuple[str, ...] = ("ja", "en"),
                 chunk_size: int = 2, clock: Callable[[], float] = time.perf_counter,
                 keep_warm_ms: int = 0, speculate_llm: bool = False, readings: dict | None = None,
                 fillers: dict[str, list[np.ndarray]] | None = None, filler_after_ms: int = 0) -> None:
        self.engine = engine
        self.asr = asr
        self.tts = tts
        self.speaker = speaker
        self.languages = languages
        self.chunk_size = chunk_size
        self.clock = clock
        self.keep_warm_s = keep_warm_ms / 1000
        self.speculate_llm = speculate_llm
        self.readings = readings or {}
        self.fillers = fillers or {}
        self.filler_after_s = filler_after_ms / 1000
        self.speed = self.volume = 1.0
        self.on_mood: Callable[[str], None] | None = None     # told each reply's mood tag (for the face)
        self.drafts_started = self.drafts_used = 0
        self._filler_turn = 0
        self._asr_jobs = ThreadPoolExecutor(max_workers=1)
        self._early: _Early | None = None
        self._warm: Future | None = None
        self._warmed_at = float("-inf")

    # ---- while the user is talking ------------------------------------------------------------------
    def listening(self, segmenter: Segmenter, prefix: np.ndarray | None = None) -> None:
        """Call after every microphone frame: keeps the GPU awake while the user talks and starts work at a
        short pause. prefix is earlier audio that belongs to the same turn."""
        if not segmenter.speaking:
            return
        pause = segmenter.take_pause()
        if pause:
            if prefix is not None:
                pause = Utterance(np.concatenate([prefix, pause.audio]), pause.end_time, pause.speech_ms,
                                  len(prefix))
            self.discard_early()
            early = _Early(pause.end_time, pause.prefix_len)
            early.future = self._asr_jobs.submit(self._anticipate, pause.audio, early.stale)
            self._early = early
            return
        if self._early and getattr(segmenter, "last_voiced", 0.0) > self._early.end_time:
            self.discard_early()                        # the user went on talking
        self._ping(self.keep_warm_s)

    def _read(self, audio, language=None):
        checked = getattr(self.asr, "transcribe_checked", None)
        if checked:
            return checked(audio, language)
        return (*self.asr.transcribe(audio, language), "")

    def _anticipate(self, audio: np.ndarray, stale: threading.Event) -> tuple[str, str, Draft | None, str]:
        if stale.is_set():                              # overtaken while waiting for the recogniser
            return "", "", None, ""
        text, lang, question = self._read(audio)
        draft = None
        if not question and self.speculate_llm and not stale.is_set() and lang in self.languages and not is_noise(text):
            try:
                draft = self.engine.draft(text, transcribed=True)
            except Exception:
                draft = None                            # the real turn will try again and report errors
            if draft:
                self.drafts_started += 1
        return text, lang, draft, question

    def discard_early(self) -> None:
        early, self._early = self._early, None
        if not early:
            return
        early.stale.set()

        def cancel(future: Future) -> None:
            if not future.exception() and future.result()[2]:
                future.result()[2].cancel()

        early.future.add_done_callback(cancel)

    def _ping(self, interval_s: float) -> None:
        """Send the ASR a moment of silence so the GPU does not drop to its idle clocks: after a gap the next
        request takes several times longer (ASR measured 290 vs 80 ms)."""
        if (self.keep_warm_s and self.clock() - self._warmed_at >= interval_s
                and (self._warm is None or self._warm.done())):
            self._warmed_at = self.clock()
            silence = np.zeros(SAMPLE_RATE // 5, np.float32)
            self._warm = self._asr_jobs.submit(self.asr.transcribe, silence, self.engine.lang.last)

    def _warm_until(self, event: threading.Event) -> None:
        """The GPU is idle while the LLM thinks; keep it awake for the first TTS request."""
        while not event.wait(LLM_WAIT_PING_S):
            self._ping(LLM_WAIT_PING_S)

    # ---- one turn -----------------------------------------------------------------------------------
    def _recognise(self, utterance: Utterance) -> tuple[str, str, Draft | None, str]:
        early = self._early
        if early and (early.end_time, early.prefix_len) == (utterance.end_time, utterance.prefix_len):
            self._early = None                          # nothing was said after that pause
            try:
                text, lang, draft, question = early.future.result()
            except Exception:
                text, lang, question = self._read(utterance.audio)
                draft = None
        else:
            self.discard_early()
            text, lang, question = self._read(utterance.audio)
            draft = None
        if lang not in self.languages:              # detected e.g. Chinese: hear it again as the current language
            text, lang, question = self._read(utterance.audio, self.engine.lang.last)
        return text, lang, draft, question

    def transcribe(self, utterance: Utterance) -> tuple[str, str]:
        text, lang, draft, _ = self._recognise(utterance)
        if draft:
            draft.cancel()
        return text, lang

    def handle(self, utterance: Utterance, on_user: Callable[[str], None] = lambda t: None,
               on_reply: Callable[[str], None] = lambda t: None, cancel: threading.Event | None = None,
               on_audio: Callable[[], None] = lambda: None,
               keep_unheard: Callable[[], bool] = lambda: False) -> VoiceTurn | None:
        """One spoken turn. None when there was nothing to answer (noise).

        Setting cancel (from another thread) stops the turn; on_audio is called when the first of the reply is
        about to be heard. A turn cancelled before anything was heard is removed from the history, unless
        keep_unheard() says the user's words stand (they pressed stop, or typed something else).
        """
        cancel = cancel or threading.Event()
        started = utterance.end_time
        timings = {"detected_ms": round((self.clock() - started) * 1000, 1)}   # silence wait
        text, lang, draft, question = self._recognise(utterance)
        timings["asr_done_ms"] = round((self.clock() - started) * 1000, 1)
        if is_noise(text) or cancel.is_set():
            if draft:
                draft.cancel()
            return None if is_noise(text) else VoiceTurn(text, lang, interrupted=True, heard=False, timings=timings)
        on_user(text)
        return self._respond(VoiceTurn(text, lang, timings=timings), started, draft, True, False, on_reply,
                             cancel, on_audio, keep_unheard, question)

    def reply_to(self, text: str, speak: bool = True, on_reply: Callable[[str], None] = lambda t: None,
                 cancel: threading.Event | None = None,
                 on_audio: Callable[[], None] = lambda: None) -> VoiceTurn:
        """One typed turn, read aloud if asked to (and the voice is available). Times count from the call."""
        self.discard_early()
        turn = VoiceTurn(text, self.engine.lang.last)
        return self._respond(turn, self.clock(), None, speak and self.tts is not None, True, on_reply,
                             cancel or threading.Event(), on_audio, lambda: True)

    def _respond(self, turn: VoiceTurn, started: float, draft: Draft | None, speak: bool, typed: bool,
                 on_reply: Callable[[str], None], cancel: threading.Event, on_audio: Callable[[], None],
                 keep_unheard: Callable[[], bool], question: str = "") -> VoiceTurn:
        text = turn.user_text

        def ms(t: float | None = None) -> float:
            return round(((t or self.clock()) - started) * 1000, 1)

        phrases: queue.Queue[str | None] = queue.Queue()
        audio: queue.Queue[tuple[str, np.ndarray] | None] = queue.Queue()
        reply_lang = [turn.lang]
        heard: list[str] = []
        finished = threading.Event()                # everything that was generated has been played
        voice_id = uuid.uuid4().hex                 # this reply's phrases share one voice (workers/tts/carry.py)

        def fetch() -> None:
            while (phrase := phrases.get()) is not None:
                if cancel.is_set():
                    continue
                try:
                    chunks = self.tts.stream(prepare_for_tts(phrase, reply_lang[0], self.readings), reply_lang[0],
                                             self.chunk_size, reply=voice_id)
                    chunks = effects(chunks, self.tts.sample_rate, self.speed, self.volume)
                    try:
                        for chunk in chunks:
                            if cancel.is_set():
                                break
                            audio.put((phrase, chunk))
                    finally:
                        close = getattr(chunks, "close", None)
                        if close:
                            close()                 # tells the worker to stop synthesising
                except Exception as e:              # keep the text conversation going without sound
                    turn.error = f"TTS/playback: {type(e).__name__}: {e}"
            audio.put(None)

        def play() -> None:
            try:
                self.speaker.prepare()              # open the device while the LLM is still thinking
            except Exception as e:
                turn.error = f"TTS/playback: {type(e).__name__}: {e}"
            filler_at = started + self.filler_after_s if self.filler_after_s and not typed else None
            current = None
            try:
                while not cancel.is_set():
                    try:
                        item = audio.get(timeout=_POLL_S)
                    except queue.Empty:
                        if filler_at and not heard and self.clock() >= filler_at:
                            filler_at = None
                            self._play_filler(reply_lang[0], cancel, turn, started, on_audio)
                        continue
                    if item is None:
                        break
                    phrase, chunk = item
                    if not heard:
                        on_audio()
                    audible_at = self.speaker.play(chunk, cancel)
                    if phrase is not current:
                        current = phrase
                        heard.append(phrase)
                    turn.timings.setdefault("first_audio_ms", ms(audible_at))
                if not cancel.is_set():
                    self.speaker.finish()
                    finished.set()
            except Exception as e:
                turn.error = f"TTS/playback: {type(e).__name__}: {e}"
            if cancel.is_set() and not finished.is_set():
                self.speaker.abort()                # drop what is still buffered
                turn.timings["stopped_ms"] = ms()

        fetcher = threading.Thread(target=fetch, daemon=True)
        player = threading.Thread(target=play, daemon=True)
        speaking_started = threading.Event()
        warmer = threading.Thread(target=self._warm_until, args=(speaking_started,), daemon=True)
        workers = [fetcher, player, warmer] if speak else []
        for thread in workers:
            thread.start()
        speech = SpeechStream()
        result: TurnResult | None = None
        completed = False

        def say(parts: list[str]) -> None:
            for p in parts if speak else []:
                turn.timings.setdefault("first_phrase_ms", ms())
                speaking_started.set()
                phrases.put(p)

        try:
            # Do not pass an uncertain command to music, memory, or either LLM.
            if question:
                turn.reply = question
                turn.timings["clarification"] = 1
            items = (question,) if question else self.engine.stream(
                text, draft=draft, cancel=cancel, on_mood=self.on_mood, transcribed=not typed)
            for item in items:
                if isinstance(item, TurnResult):
                    result = item
                    turn.reply, turn.lang = item.text, item.lang
                    if item.error != "interrupted":
                        turn.error = item.error or turn.error
                    if item.timings.get("speculative"):
                        turn.timings["speculative"] = 1
                        self.drafts_used += 1
                else:
                    reply_lang[0] = turn.lang if question else self.engine.lang.forced or self.engine.lang.last
                    on_reply(item)
                    say(speech.feed(item))
            say(speech.flush())
            completed = True
        finally:
            if not completed:
                cancel.set()                        # do not read the rest aloud
            speaking_started.set()
            if speak:
                warmer.join()
                phrases.put(None)
                player.join()
                if not cancel.is_set():
                    fetcher.join()
        if question and cancel.is_set() and not finished.is_set():
            turn.interrupted, turn.heard = True, bool(heard)
            turn.reply = heard_text(heard, turn.lang)
        if cancel.is_set() and not finished.is_set() and result:
            turn.interrupted = True
            if not typed:                           # typed turns keep the text that was on the screen
                turn.heard = bool(heard)
                if heard:
                    turn.reply = heard_text(heard, turn.lang)
                    self.engine.amend_reply(result, turn.reply)
                else:
                    turn.reply = ""
                    if keep_unheard():
                        self.engine.amend_reply(result, "")
                    else:
                        self.engine.retract(result)
                        turn.retracted = True
        return turn

    def _play_filler(self, lang: str, cancel: threading.Event, turn: VoiceTurn, since: float,
                     on_audio: Callable[[], None]) -> None:
        """A short ready-made sound while the reply is late. It does not count as the reply."""
        choices = self.fillers.get(lang)
        if not choices:
            return
        audio = choices[self._filler_turn % len(choices)]
        self._filler_turn += 1
        on_audio()                                  # the speaker is audible from here on
        started = self.speaker.play(audio, cancel)
        turn.timings["filler_ms"] = round((started - since) * 1000, 1)


def make_fillers(tts, phrases: dict[str, list[str]], chunk_size: int = 8,
                 readings: dict | None = None) -> dict[str, list[np.ndarray]]:
    """Synthesise the filler sounds once at start-up."""
    made: dict[str, list[np.ndarray]] = {}
    for lang, texts in phrases.items():
        for text in texts:
            chunks = list(tts.stream(prepare_for_tts(text, lang, readings), lang, chunk_size))
            if chunks:
                made.setdefault(lang, []).append(np.concatenate(chunks))
    return made

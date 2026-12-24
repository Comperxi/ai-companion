"""One conversation turn: language -> (music command) -> memory -> prompt -> streamed reply -> cleanup -> storage.

The store is the source of truth for history: every turn the prompt is rebuilt from it, so summaries and
"forget that" take effect immediately and a restart continues where the last session stopped.
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol

from ..config import AppConfig
from ..llm.delegation import BackgroundTask, MARKER
from ..llm.routing import front_stream, handoff
from ..llm.phrase_splitter import PhraseSplitter
from ..llm.targets import ChatModel
from ..persona import DisplayStream, LanguageState, Persona, PromptBuilder, Turn, find_mood, padded_system
from ..store import Message, Store
from .draft import DeltaBuffer, Draft
from .summary import Summarizer

REPLY_ATTEMPTS = 3          # a reply with nothing in it to say (a bare "[soft?]") is asked for again


class MemoryHooks(Protocol):
    """What the engine asks of long-term memory (companion.memory.service)."""

    def changes_before_reply(self, user_text: str) -> bool: ...
    def handle_command(self, user_text: str, user_message_id: int) -> str | None: ...
    def recall(self, user_text: str) -> list[str]: ...
    def after_turn(self, user_text: str, user_message_id: int, reply_message_id: int | None = None) -> None: ...


class MusicHooks(Protocol):
    """What the engine asks of the music player (companion.music.service)."""

    def parse(self, text: str) -> object | None: ...
    def request(self, text: str): ...               # -> a MusicRequest (wait(cancel) -> context lines) or None
    def keep(self, request) -> None: ...


@dataclass
class TurnResult:
    text: str
    lang: str
    user_message_id: int
    assistant_message_id: int | None = None
    error: str | None = None
    memories: list[str] = field(default_factory=list)
    note: str | None = None                      # e.g. what an explicit memory command did
    timings: dict = field(default_factory=dict)  # milliseconds from the moment the user's text arrived
    music: object | None = None                  # the music command this turn gave, if it was one


class ChatEngine:
    def __init__(self, store: Store, persona: Persona, model: ChatModel, config: AppConfig,
                 memory: MemoryHooks | None = None, summarizer: Summarizer | None = None,
                 pad_system: bool = False, channel: str = "voice") -> None:
        self.channel = channel                  # told to the character: "voice" (read aloud) or "text"
        self.store = store
        self.model = model
        self.back: BackgroundTask | None = None
        self.pending_reply: int | None = None
        self.back_error: str | None = None
        self.max_tokens: int | None = None
        self.memory = memory
        self.summarizer = summarizer
        self.music: MusicHooks | None = None    # set by the application (and shared with Discord)
        self.builder = PromptBuilder(persona, history_tokens=config.history.max_tokens)
        if pad_system:
            self.builder.system = padded_system(self.builder)
        self.lang = LanguageState(allowed=config.languages, last=config.languages[0])
        previous = store.last_messages(1)
        if previous:
            self.lang.last = previous[0].lang

    def history(self, before_id: int | None = None) -> tuple[str | None, list[Turn]]:
        """(summary of older turns, the turns after it) as they stood before message before_id."""
        summary = self.store.latest_summary()
        after = summary[1] if summary else 0
        turns = [Turn(m.role, m.content) for m in self.store.messages(after_id=after)
                 if before_id is None or m.id < before_id]
        return (summary[0] if summary else None), turns

    def collect(self) -> str | None:
        if not self.back:
            return None
        answer = self.back.collect()
        if answer is None:
            return None
        message_id, self.pending_reply = self.pending_reply, None
        if message_id is None or not any(m.id == message_id for m in self.store.messages(message_id - 1)):
            return None
        self.store.set_message_content(message_id, answer)
        return answer

    def _stream(self, bundle, text):
        if self.back is None:
            return self.model.stream(bundle.messages, bundle.max_tokens)
        limit = min(bundle.max_tokens, self.max_tokens or bundle.max_tokens)
        return front_stream(self.model, bundle.messages, limit, text, self.back)

    def draft(self, user_text: str, *, transcribed: bool = False) -> Draft | None:
        """Start generating a reply before the user's turn is known to be over. Stores and changes nothing;
        pass the result to stream() to use it, or cancel() it. None if this text must not be anticipated."""
        if self.memory and self.memory.changes_before_reply(user_text):
            return None
        if self.music and self.music.parse(user_text):
            return None                 # a command is carried out only once the user has finished
        lang = copy.copy(self.lang).resolve(user_text)
        memories = self.memory.recall(user_text) if self.memory else None
        summary, history = self.history()
        now = self.store.now()
        bundle = self.builder.build(history, user_text, lang, memories, summary=summary, channel=self.channel,
                                    now=now, transcribed=transcribed)
        buffer = DeltaBuffer(self._stream(bundle, user_text))
        return Draft(user_text, memories, bundle.messages, buffer, now)

    def retract(self, result: TurnResult) -> None:
        """The turn did not happen after all (nothing was heard and the user went on talking)."""
        if self.music and result.music:
            self.music.keep(result.music)
        self.store.forget_messages([i for i in (result.user_message_id, result.assistant_message_id) if i])

    def amend_reply(self, result: TurnResult, heard: str) -> None:
        """An interrupted reply is remembered only as far as it was actually heard."""
        result.text = heard
        if result.assistant_message_id:
            self.store.set_message_content(result.assistant_message_id, heard)
        elif heard:
            result.assistant_message_id = self.store.add_message("assistant", heard, result.lang)

    def stream(self, user_text: str, draft: Draft | None = None, cancel: threading.Event | None = None,
               on_mood: Callable[[str], None] | None = None, *, transcribed: bool = False) -> Iterator[str | TurnResult]:
        """Yields pieces of the reply as they can be shown, then one TurnResult.

        The user's message is stored first, so it survives a failed or interrupted reply. A draft made for the
        same text and the same history is used instead of a new request. Setting cancel ends the reply.
        on_mood is told the reply's mood tag, if it has one, as soon as it arrives.
        """
        t0 = time.perf_counter()

        def ms() -> float:
            return round((time.perf_counter() - t0) * 1000, 1)

        lang = self.lang.resolve(user_text)
        user_id = self.store.add_message("user", user_text, lang)
        result = TurnResult("", lang, user_id)
        shown = DisplayStream()
        splitter = PhraseSplitter()
        source: DeltaBuffer | None = None
        delegated = False
        try:
            if draft and draft.user_text != user_text:
                draft.cancel()
                draft = None
            # started first: the player works while the memory is searched
            result.music = self.music.request(user_text) if self.music else None
            memories = None
            if self.memory:
                result.note = self.memory.handle_command(user_text, user_id)
                memories = draft.memories if draft else self.memory.recall(user_text)
                result.memories = memories
                result.timings["memory_ms"] = ms()
            music = None
            if result.music:            # the reply is about what the player did, so wait for it
                music = result.music.wait(cancel)
                result.timings["music_ms"] = ms()
            summary, history = self.history(user_id)
            now = draft.now if draft and draft.now else self.store.now()   # a new minute keeps the draft
            bundle = self.builder.build(history, user_text, lang, memories, summary=summary,
                                        channel=self.channel, now=now, music=music, transcribed=transcribed)
            if result.music and cancel and cancel.is_set():
                if draft:
                    draft.cancel()
                source = DeltaBuffer(iter(()))      # stopped while waiting for the player: ask for nothing
            elif draft and draft.messages == bundle.messages:
                source = draft.buffer
                result.timings["speculative"] = 1
            else:                       # no draft, or the conversation changed since it was started
                if draft:
                    draft.cancel()
                source = DeltaBuffer(self._stream(bundle, user_text))
            for attempt in range(1, REPLY_ATTEMPTS + 1):
                raw, mood = "", None
                for delta in source.deltas(cancel):
                    if self.back and delta == MARKER:
                        if cancel and cancel.is_set():
                            break
                        previous = self.back.future
                        delta = handoff(self.back, bundle.messages, lang)
                        delegated = self.back.future is not previous
                        result.timings["delegated"] = int(delegated)
                    result.timings.setdefault("first_token_ms", ms())
                    if on_mood and not mood and len(raw) < 200:     # the tag comes at the start
                        raw += delta
                        mood = find_mood(raw)
                        if mood:
                            on_mood(mood)
                    if "first_phrase_ms" not in result.timings and splitter.feed(delta):
                        result.timings["first_phrase_ms"] = ms()
                    piece = shown.feed(delta)
                    if piece:
                        yield piece
                piece = shown.flush()
                if piece:
                    yield piece
                if shown.text or shown.shown or attempt == REPLY_ATTEMPTS or (cancel and cancel.is_set()):
                    break
                result.timings["retries"] = attempt              # nothing was said: ask again
                shown, splitter = DisplayStream(), PhraseSplitter()
                source = DeltaBuffer(self._stream(bundle, user_text))
            result.text = shown.text
            if cancel and cancel.is_set():
                result.error = "interrupted"
            elif not result.text:
                result.error = "empty reply"
        except KeyboardInterrupt:
            result.error = "interrupted"
            result.text = shown.shown
        except Exception as e:  # network / API / database trouble: report it, keep the conversation usable
            result.error = f"{type(e).__name__}: {e}"
            result.text = shown.shown
        finally:
            if source:
                source.cancel()
            elif draft:
                draft.cancel()
            # also runs when the caller stops reading the stream: keep what was actually shown
            text = result.text or shown.shown
            if text:
                result.text = text
                result.assistant_message_id = self.store.add_message("assistant", text, lang)
                if delegated:
                    self.pending_reply = result.assistant_message_id
            result.timings["total_ms"] = ms()
            self.store.add_turn_log(user_id, result.assistant_message_id, self.model.name, result.timings,
                                    result.error)
        if self.memory and not result.error:
            self.memory.after_turn(user_text, user_id, result.assistant_message_id)
        if self.summarizer and not result.error:
            self.summarizer.after_turn()
        yield result

    def reply(self, user_text: str) -> TurnResult:
        result = None
        for item in self.stream(user_text):
            if isinstance(item, TurnResult):
                result = item
        assert result is not None
        return result

    def recent(self, n: int = 6) -> list[Message]:
        return self.store.last_messages(n)

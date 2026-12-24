"""Keep the prompt bounded (spec 6.4) and write one diary memory per past day (spec 6.5).

- When the not-yet-summarised history grows past history.summarize_over_tokens, everything except the most
  recent part is folded into the running summary.
- A finished day gets a short summary stored as a "diary" memory, found later by similarity.
"""
from __future__ import annotations

import threading
from datetime import date

from ..config import HistoryConfig
from ..llm.targets import ChatModel
from ..memory.embed import Embedder
from ..memory.extract import conversation_language
from ..persona import estimate_tokens
from ..persona.language import LANG_NAMES
from ..store import Message, Store

SUMMARY_SYSTEM = """You keep a running summary of a conversation between the USER and their AI companion, so the
companion can continue it later. Merge the previous summary (if any) with the new lines: topics, what the USER
said about themselves, how they felt, anything promised or left open. Newer information wins. Facts only, no
commentary, at most 120 words. Write in {language}. Return only the summary."""

DIARY_SYSTEM = """Write the AI companion's short diary entry about its conversation with the USER on {day}: what the
USER talked about, what happened to them and anything left open. 2 to 4 plain sentences, facts only, nothing
that was not said. Write in {language}. Return only the entry."""

_MAX_DIARIES = 7      # per run: after a long break only the latest days are written


def _transcript(messages: list[Message]) -> str:
    return "\n".join(f"{'USER' if m.role == 'user' else 'ASSISTANT'}: {m.content}" for m in messages)


class Summarizer:
    def __init__(self, store: Store, model: ChatModel, embedder: Embedder, config: HistoryConfig,
                 lock: threading.Lock, background: bool = True) -> None:
        self.store = store
        self.model = model
        self.embedder = embedder
        self.config = config
        self.lock = lock                  # shared with memory updates, so "forget" cannot race a summary
        self.background = background
        self.last_error: str | None = None
        self._thread: threading.Thread | None = None

    # ---- running summary ---------------------------------------------------------------------------
    def _pending(self) -> tuple[str | None, list[Message]]:
        latest = self.store.latest_summary()
        return (latest[0], self.store.messages(after_id=latest[1])) if latest else (None, self.store.messages())

    def needed(self) -> bool:
        return sum(estimate_tokens(m.content) + 4 for m in self._pending()[1]) > self.config.summarize_over_tokens

    def _split(self, messages: list[Message]) -> list[Message]:
        """The older messages to fold away; what stays starts with a user message."""
        used, start = 0, len(messages)
        while start > 0:
            cost = estimate_tokens(messages[start - 1].content) + 4
            if used + cost > self.config.keep_recent_tokens:
                break
            used += cost
            start -= 1
        while start < len(messages) and messages[start].role != "user":
            start += 1
        return messages[:start]

    def summarize(self) -> bool:
        """Fold old history into the summary if it has grown too long. True when a summary was written."""
        with self.lock:
            if not self.needed():
                return False
            previous, messages = self._pending()
            old = self._split(messages)
            if not old:
                return False
            lang = conversation_language(old)
            user = (f"PREVIOUS SUMMARY:\n{previous}\n\n" if previous else "") + f"NEW LINES:\n{_transcript(old)}"
            text = self.model.complete(
                [{"role": "system", "content": SUMMARY_SYSTEM.format(language=LANG_NAMES.get(lang, lang))},
                 {"role": "user", "content": user}], max_tokens=400, temperature=0.2).strip()
            if not text:
                return False
            self.store.add_summary(text, old[-1].id)
            return True

    def after_turn(self) -> None:
        if not self.needed():
            return
        if not self.background:
            self.run_safely(self.summarize)
        elif not (self._thread and self._thread.is_alive()):
            self._thread = threading.Thread(target=self.run_safely, args=(self.summarize,), daemon=True)
            self._thread.start()

    # ---- diary -------------------------------------------------------------------------------------
    def write_diaries(self, today: date) -> int:
        written = 0
        with self.lock:
            missing = [d for d in self.store.days_before(today.isoformat()) if not self.store.get_meta(f"diary:{d}")]
            for day in missing[-_MAX_DIARIES:]:
                messages = self.store.messages_on(day)
                if sum(m.role == "user" for m in messages) >= 2:        # a lone greeting is not worth a diary
                    lang = conversation_language(messages)
                    text = self.model.complete(
                        [{"role": "system",
                          "content": DIARY_SYSTEM.format(day=day, language=LANG_NAMES.get(lang, lang))},
                         {"role": "user", "content": _transcript(messages)}],
                        max_tokens=300, temperature=0.3).strip()
                    if text:
                        vector = self.embedder.encode_passages([text])[0]
                        self.store.add_memory("diary", text, lang, 2, day, [m.id for m in messages], vector)
                        written += 1
                self.store.set_meta(f"diary:{day}", "done")
        return written

    # ---- helpers -----------------------------------------------------------------------------------
    def run_safely(self, task) -> None:
        try:
            task()
            self.last_error = None
        except Exception as e:      # tried again after a later turn
            self.last_error = f"summary: {type(e).__name__}: {e}"

    def wait(self) -> None:
        if self._thread:
            self._thread.join()

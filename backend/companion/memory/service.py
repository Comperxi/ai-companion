"""Long-term memory as the application uses it: recall per turn, extraction in the background,
and the explicit "remember" / "forget" requests."""
from __future__ import annotations

import threading
from datetime import date
from typing import Callable

from ..config import MemoryConfig
from ..llm.targets import ChatModel
from ..store import Memory, Message, Store
from .commands import command_of
from .embed import Embedder
from .extract import conversation_language, extract
from .jsonutil import parse_object
from .merge import MergeReport, merge
from .retrieve import describe, select

FORGET_SYSTEM = """The user of an AI companion asked it to forget something. You get the recent conversation (the
last line is the request) and stored memories. Choose exactly what the user asked to be forgotten - usually the
thing mentioned just before, or the topic they name. If nothing matches, choose nothing.
Return JSON: {"memory_ids": [], "message_ids": []}
memory_ids: memories to delete. message_ids: conversation lines that state the forgotten thing (include the
assistant's lines that repeat it)."""

_RECENT = 6         # messages looked at for "forget that" and "remember this"
_FORGET_SCAN = 60   # memories offered to the LLM when similarity search is not available yet


class MemoryService:
    def __init__(self, store: Store, embedder: Embedder, model: ChatModel, config: MemoryConfig,
                 today: Callable[[], date] | None = None, background: bool = True,
                 lock: threading.Lock | None = None) -> None:
        self.store = store
        self.embedder = embedder
        self.model = model
        self.config = config
        self.today = today or (lambda: store.now().date())
        self.background = background          # False: run "remember" inline (tests, evaluation)
        self.last_error: str | None = None
        # one memory update at a time (also taken by the summariser; shared by every conversation on this store)
        self.lock = lock or threading.Lock()
        self._threads: list[threading.Thread] = []

    # ---- used by the chat engine ------------------------------------------------------------------
    def recall(self, query: str) -> list[str]:
        try:
            return [describe(m) for m in select(self.store, self.embedder, query, self.config, self.today())]
        except Exception as e:  # a conversation without memories is better than no reply
            self.last_error = f"recall: {type(e).__name__}: {e}"
            return []

    def changes_before_reply(self, user_text: str) -> bool:
        """True if answering this needs memory to change first, so no reply may be prepared ahead."""
        return command_of(user_text) == "forget"

    def handle_command(self, user_text: str, user_message_id: int) -> str | None:
        """"Forget" runs before the reply so the reply no longer sees what was deleted."""
        if command_of(user_text) != "forget":
            return None
        try:
            return self.forget(user_message_id)
        except Exception as e:
            self.last_error = f"forget: {type(e).__name__}: {e}"
            return "忘れる処理に失敗しました。/memories と /forget で削除できます"

    def after_turn(self, user_text: str, user_message_id: int, reply_message_id: int | None = None) -> None:
        command = command_of(user_text)
        if command == "forget":
            # the request and the answer to it name the forgotten thing: keep them out of later prompts too
            self.store.forget_messages([i for i in (user_message_id, reply_message_id) if i])
        elif command == "remember":
            if self.background:
                th = threading.Thread(target=self.remember, args=(user_message_id,), daemon=True)
                self._threads.append(th)
                th.start()
            else:
                self.remember(user_message_id)

    def wait(self) -> None:
        for th in self._threads:
            th.join()
        self._threads.clear()

    # ---- updates ----------------------------------------------------------------------------------
    def _digest(self, messages: list[Message], explicit: bool = False) -> MergeReport:
        lang = conversation_language(messages)
        candidates = extract(self.model, messages, self.today(), explicit=explicit, lang=lang)
        report = merge(self.store, self.embedder, self.model, candidates, lang,
                       [m.id for m in messages if m.role == "user"], self.config.merge_similarity)
        self.store.mark_extracted(m.id for m in messages)
        return report

    def process_pending(self) -> MergeReport:
        """Extract everything not processed yet. Messages stay pending when something fails."""
        total = MergeReport()
        with self.lock:
            try:
                while batch := self.store.unextracted(self.config.extract_batch):
                    report = self._digest(batch)
                    total.added += report.added
                    total.updated += report.updated
                    total.duplicates += report.duplicates
                self.last_error = None
            except Exception as e:
                self.last_error = f"extract: {type(e).__name__}: {e}"
        return total

    def remember(self, user_message_id: int) -> MergeReport | None:
        with self.lock:
            try:
                recent = [m for m in self.store.last_messages(_RECENT + 2) if m.id <= user_message_id][-_RECENT:]
                return self._digest(recent, explicit=True)
            except Exception as e:
                self.last_error = f"remember: {type(e).__name__}: {e}"
                return None

    def forget(self, user_message_id: int) -> str:
        """Delete what the user asked to forget and hide the lines that state it."""
        with self.lock:
            recent = [m for m in self.store.last_messages(_RECENT + 2) if m.id <= user_message_id][-_RECENT:]
            request = recent[-1].content
            candidates: dict[int, Memory] = {}
            recent_ids = {m.id for m in recent}
            for m in self.store.memories():
                if recent_ids & set(m.source_ids):
                    candidates[m.id] = m
            if getattr(self.embedder, "ready", True):
                context = " ".join(x.content for x in recent[-3:])
                for query in (request, context):
                    for m, _ in self.store.search_memories(self.embedder.encode_query(query), 8):
                        candidates[m.id] = m
            else:  # the embedding model is still loading: let the LLM look through the newest memories
                candidates.update({m.id: m for m in self.store.memories()[-_FORGET_SCAN:]})
            convo = "\n".join(f"line {m.id} {m.role.upper()}: {m.content}" for m in recent)
            listed = "\n".join(f"id {m.id}: {m.content}" for m in candidates.values()) or "(none)"
            reply = self.model.complete(
                [{"role": "system", "content": FORGET_SYSTEM},
                 {"role": "user", "content": f"CONVERSATION:\n{convo}\n\nMEMORIES:\n{listed}"}],
                max_tokens=300, temperature=0.0, json_mode=True)
            obj = parse_object(reply)
            ids = [i for i in obj.get("memory_ids") or [] if i in candidates]
            lines = {i for i in obj.get("message_ids") or [] if i in recent_ids and i != user_message_id}
            for i in ids:
                lines |= set(candidates[i].source_ids)       # the lines a deleted memory came from
                self.store.delete_memory(i)
            lines.discard(user_message_id)
            self._drop_diaries(lines)
            self.store.forget_messages(sorted(lines))
            self.store.mark_extracted([user_message_id])     # the request itself holds nothing to keep
            if not ids and not lines:
                return "忘れる対象が見つかりませんでした"
            return f"記憶 {len(ids)} 件を削除し、関係する発言 {len(lines)} 件を会話の参照から外しました"

    def _drop_diaries(self, message_ids: set[int]) -> None:
        """A diary written from a forgotten line is deleted and written again without it."""
        for m in self.store.memories(("diary",)):
            if message_ids & set(m.source_ids):
                self.store.delete_memory(m.id)
                self.store.set_meta(f"diary:{m.due_date}", "")

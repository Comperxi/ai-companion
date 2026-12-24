"""Wire the parts together for one session (used by the CLI and the evaluation scripts)."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .chat import ChatEngine
from .chat.summary import Summarizer
from .config import AppConfig, load_app_config
from .llm.delegation import BackgroundTask
from .llm.manager import LLMManager
from .llm.targets import ChatModel, llm_candidate
from .memory import E5Embedder, Embedder, MemoryService
from .persona import load_persona
from .store import Store
from .store.backup import daily_backup

DB_NAME = "companion.db"


class SetupError(RuntimeError):
    """Something the user has to fix before a session can start (e.g. a missing API key)."""


@dataclass
class SideConversation:
    engine: ChatEngine
    memory: MemoryService
    summarizer: Summarizer

    def maintain(self, extract: bool = True) -> None:
        """Memories from the new lines (unless switched off) and the history summary. The diaries, which cover
        every conversation, are written by the session."""
        if extract:
            self.memory.process_pending()
        self.summarizer.run_safely(self.summarizer.summarize)

    @property
    def last_error(self) -> str | None:
        return self.memory.last_error or self.summarizer.last_error

    def wait(self) -> None:
        self.memory.wait()
        self.summarizer.wait()


@dataclass
class Session:
    config: AppConfig
    data_dir: Path
    store: Store
    model: ChatModel
    engine: ChatEngine
    memory: MemoryService
    summarizer: Summarizer
    backup_error: str | None = None
    resources: ExitStack = field(default_factory=ExitStack)

    def conversation(self, source: str, channel: str = "text") -> "SideConversation":
        """Another conversation (e.g. Discord) with its own recent history, sharing the long-term memory."""
        store = self.store.view(source)
        memory = MemoryService(store, self.memory.embedder, self.model, self.config.memory,
                               background=self.memory.background, lock=self.memory.lock)
        summarizer = Summarizer(store, self.model, self.memory.embedder, self.config.history, memory.lock,
                                background=self.summarizer.background)
        engine = ChatEngine(store, self.engine.builder.persona, self.model, self.config, memory=memory,
                            summarizer=summarizer, channel=channel)
        engine.builder = self.engine.builder        # the same character, with the user's changes to it
        engine.music = self.engine.music            # the same player on this PC
        return SideConversation(engine, memory, summarizer)

    def maintain(self) -> None:
        """Background upkeep when the user is quiet or leaving: memories, history summary, diaries.
        Failures are recorded (last_error) and retried next time."""
        self.memory.process_pending()
        self.summarizer.run_safely(self._summaries)
        self.backup()

    def backup(self) -> None:
        """Today's copy of the database, if it has not been made yet."""
        try:
            daily_backup(self.store, self.data_dir / "backups")
            self.backup_error = None
        except Exception as e:
            self.backup_error = f"backup: {type(e).__name__}: {e}"

    def _summaries(self) -> None:
        self.summarizer.summarize()
        self.summarizer.write_diaries(self.store.now().date())

    @property
    def last_error(self) -> str | None:
        return self.memory.last_error or self.summarizer.last_error or self.backup_error

    def wait(self) -> None:
        self.memory.wait()
        self.summarizer.wait()

    def close(self) -> None:
        try:
            self.wait()
            if self.engine.back and self.engine.back.future:
                self.engine.back.finish()
                self.engine.collect()
        finally:
            self.resources.close()


def open_session(config: AppConfig | None = None, data_dir: str | Path | None = None, llm: str | None = None,
                 model: ChatModel | None = None, embedder: Embedder | None = None,
                 now: Callable[[], datetime] = datetime.now, background: bool = True) -> Session:
    """model / embedder / now replace the configured ones (tests and evaluation).
    background=False runs "remember this" inline instead of in a thread."""
    config = config or load_app_config()
    with ExitStack() as resources:
        pad = False
        back = None
        problem = None
        if model is None:
            candidates = config.candidates()
            name = llm or config.llm
            front = resources.enter_context(LLMManager(candidates))
            try:
                front.switch(name)
            except (ValueError, RuntimeError, OSError) as error:
                raise SetupError(f"{name}: {error}") from error
            model = ChatModel.from_candidate(candidates, name)
            model.target = front.target
            pad = bool(front.models[name].get("pad_system"))
            back = BackgroundTask(candidates)
            if model.target.backend == "llama":
                back.presenter = model.stream
            resources.callback(back.close)
            if config.back_llm != "off":
                try:
                    target = llm_candidate(candidates, config.back_llm)
                    if (model.target.backend == "llama" and target.get("backend") == "openai"
                            and not candidates["share_context_with_api"]):
                        raise ValueError("会話共有が無効です")
                    back.manager.switch(config.back_llm)
                except (KeyError, ValueError, RuntimeError, OSError) as error:
                    problem = f"バック未接続: {error}"
        directory = config.resolve_data_dir(data_dir)
        store = Store(directory / DB_NAME, now=now)
        resources.callback(store.close)
        if embedder is None:
            embedder = E5Embedder(config.memory.embedding_model)
            embedder.warm_up()
        memory = MemoryService(store, embedder, model, config.memory, background=background)
        summarizer = Summarizer(store, model, embedder, config.history, memory.lock, background=background)
        engine = ChatEngine(store, load_persona(config.character), model, config, memory=memory,
                            summarizer=summarizer, pad_system=pad)
        engine.back, engine.back_error = back, problem
        if back:
            engine.max_tokens = candidates["max_tokens"]
        session = Session(config, directory, store, model, engine, memory, summarizer)
        session.backup()
        session.resources = resources.pop_all()
        return session

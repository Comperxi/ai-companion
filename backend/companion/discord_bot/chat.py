"""The conversation held on Discord: its own recent history, the same character and long-term memory."""
from __future__ import annotations

import threading
from typing import Any, Callable

from ..chat.idle import IdleRunner
from ..persona import LanguageState

SOURCE = "discord"
NOT_READY = "（いま準備中です。少し待ってから、もう一度送ってください）"
FAILED = "（返事を作れませんでした。接続の問題かもしれません。もう一度送ってください）"


class DiscordChat:
    """Replies one at a time. The session may be replaced (settings) or closed at any moment: detach() is
    called before that, and waits for what is in progress."""

    def __init__(self, session: Callable[[], Any], settings: Callable[[], dict],
                 on_error: Callable[[str], None] = lambda message: None) -> None:
        self._session = session                  # -> the open companion.app.Session, or None
        self._settings = settings                # -> the settings now in effect
        self._on_error = on_error
        self._lock = threading.Lock()
        self._owner: Any = None                  # the session self._conversation belongs to
        self._conversation: Any = None
        self._idle: IdleRunner | None = None

    def reply(self, text: str) -> str:
        with self._lock:
            session = self._session()
            if session is None:
                return NOT_READY
            try:
                conversation = self._open(session)
                self._idle.cancel()
                self._apply(session, conversation.engine)
                result = conversation.engine.reply(text)
            except Exception as e:               # e.g. the database: the bot stays up
                self._on_error(f"Discord: {type(e).__name__}: {e}")
                return FAILED
            self._idle.poke()
            if result.error:
                self._on_error(f"Discord: {result.error}")
            return result.text or FAILED

    def detach(self) -> None:
        """Let go of the session: wait for the reply and the background work using it."""
        with self._lock:
            if self._idle:
                self._idle.wait()
            if self._conversation:
                self._conversation.wait()
            self._owner = self._conversation = self._idle = None

    def _open(self, session: Any) -> Any:
        if self._owner is not session:
            if self._idle:
                self._idle.cancel()
            self._conversation = session.conversation(SOURCE)
            self._owner = session
            conversation = self._conversation
            self._idle = IdleRunner(session.config.memory.extract_idle_s, lambda: self._maintain(conversation))
        return self._conversation

    def _apply(self, session: Any, engine: Any) -> None:
        engine.builder = session.engine.builder          # a changed character applies at once
        engine.music = session.engine.music              # music asked for here plays on this PC
        fixed = self._settings()["reply_language"]
        if fixed != "auto":
            engine.lang = LanguageState(forced=fixed, allowed=(fixed,), last=fixed)
        elif engine.lang.forced:
            engine.lang = LanguageState(allowed=session.config.languages, last=engine.lang.last)

    def _maintain(self, conversation: Any) -> None:
        try:
            conversation.maintain(extract=self._settings()["auto_memory"])
        except Exception as e:
            self._on_error(f"Discord: {type(e).__name__}: {e}")
            return
        if conversation.last_error:
            self._on_error(f"Discord: {conversation.last_error}")

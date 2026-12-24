"""Start and stop the bot to match the settings, and say what state it is in."""
from __future__ import annotations

import os
import threading
from typing import Any, Callable

from . import bot as bot_module
from .rules import Incoming, split_message, wanted

TOKEN_ENV = "DISCORD_BOT_TOKEN"         # read from the environment only: never stored, shown or logged


class DiscordService:
    """state: off | no_owner | no_token | no_library | connecting | ready | error"""

    def __init__(self, chat: Any, token: Callable[[], str | None] = lambda: os.environ.get(TOKEN_ENV),
                 bot_factory: Callable[..., Any] = bot_module.Bot,
                 installed: Callable[[], bool] = bot_module.available) -> None:
        self.chat = chat
        self._token = token
        self._bot_factory = bot_factory
        self._installed = installed
        self._lock = threading.Lock()               # one start or stop at a time
        self._bot: Any = None
        self._owner: str | None = None
        self._channel: str | None = None
        self.state, self.detail = "off", None

    def status(self) -> dict:
        return {"state": self.state, "detail": self.detail}

    def apply(self, enabled: bool, owner_id: str | None, channel_id: str | None) -> None:
        """Make the bot match these settings (restarting it only if something changed)."""
        with self._lock:
            if enabled and self._bot and (owner_id, channel_id) == (self._owner, self._channel) \
                    and self.state in ("connecting", "ready"):
                return
            self._halt()
            self._owner, self._channel = owner_id, channel_id
            if not enabled:
                self.state = "off"
            elif not owner_id:
                self.state = "no_owner"
            elif not (token := self._token()):
                self.state = "no_token"
            elif not self._installed():
                self.state = "no_library"
            else:
                self.state = "connecting"
                handle: list[Any] = []

                def on_state(state: str, detail: str | None = None) -> None:
                    if handle and handle[0] is self._bot:         # not from a bot already replaced
                        self.state, self.detail = state, detail

                self._bot = self._bot_factory(token, self.accepts, self.answer, on_state)
                handle.append(self._bot)
                self._bot.start()

    def stop(self) -> None:
        with self._lock:
            self._halt()
            self.state = "off"

    def accepts(self, message: Incoming) -> bool:
        return wanted(message, self._owner, self._channel)

    def answer(self, text: str) -> list[str]:
        return split_message(self.chat.reply(text))

    def _halt(self) -> None:
        old, self._bot = self._bot, None
        self.detail = None
        if old:
            old.stop()

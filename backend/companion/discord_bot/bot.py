"""The only module that uses discord.py (imported when a bot starts, so everything else runs without it).
The client has its own thread and event loop."""
from __future__ import annotations

import asyncio
import importlib.util
import re
import threading
from typing import Any, Callable

from .rules import Incoming


def available() -> bool:
    return importlib.util.find_spec("discord") is not None


def strip_mention(text: str, bot_id: int) -> str:
    """The message without the mention of the bot itself."""
    return re.sub(rf"<@!?{bot_id}>", "", text).strip()


def describe(error: BaseException, token: str) -> str:
    """What to show the user about a failure. The token never appears in it."""
    known = {"LoginFailure": "トークンが正しくありません",
             "PrivilegedIntentsRequired": "Developer Portal で Message Content Intent を有効にしてください"}
    name = type(error).__name__
    return known.get(name) or f"{name}: {error}".replace(token, "***")[:300]


class Bot:
    def __init__(self, token: str, accepts: Callable[[Incoming], bool], answer: Callable[[str], list[str]],
                 on_state: Callable[[str, str | None], None]) -> None:
        self._token = token
        self._accepts = accepts
        self._answer = answer
        self._on_state = on_state
        self._client: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 20.0) -> None:
        self._stopping.set()
        client, loop = self._client, self._loop
        if client and loop and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(client.close(), loop)
            except RuntimeError:                        # the loop ended meanwhile
                pass
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as e:
            self._on_state("error", describe(e, self._token))
        else:
            if not self._stopping.is_set():
                self._on_state("error", "接続が終了しました")

    async def _main(self) -> None:
        import discord

        intents = discord.Intents.none()
        intents.guilds = True
        intents.guild_messages = True
        intents.dm_messages = True
        intents.message_content = True                  # has to be switched on in the Developer Portal too
        # a reply must never ping anyone, whatever the model writes
        client = discord.Client(intents=intents, allowed_mentions=discord.AllowedMentions.none())

        @client.event
        async def on_ready() -> None:
            self._on_state("ready", str(client.user))

        @client.event
        async def on_message(message: Any) -> None:
            incoming = Incoming(message.author.id, message.author.bot, message.channel.id, message.guild is None,
                                strip_mention(message.content, client.user.id))
            if not self._accepts(incoming):
                return
            try:
                async with message.channel.typing():
                    parts = await asyncio.to_thread(self._answer, incoming.text)
                for part in parts:
                    await message.channel.send(part)
            except Exception as e:                      # e.g. no permission to send in the channel
                self._on_state("ready", f"送信に失敗しました: {describe(e, self._token)}")

        async with client:
            self._client, self._loop = client, asyncio.get_running_loop()
            if self._stopping.is_set():
                return
            await client.start(self._token)

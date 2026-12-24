"""Talking with the companion on Discord, text only (docs/phase8.md, docs/discord.md)."""
from .chat import DiscordChat
from .rules import Incoming, split_message, wanted
from .service import TOKEN_ENV, DiscordService

__all__ = ["TOKEN_ENV", "DiscordChat", "DiscordService", "Incoming", "split_message", "wanted"]

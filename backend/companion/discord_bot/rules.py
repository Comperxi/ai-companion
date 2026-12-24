"""Which Discord messages are answered, and how a long reply is cut into messages."""
from __future__ import annotations

from dataclasses import dataclass

LIMIT = 2000        # Discord's limit for one message
_BREAKS = ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "、", " ")


@dataclass(frozen=True)
class Incoming:
    author_id: int
    from_bot: bool
    channel_id: int
    direct: bool          # a direct message to the bot
    text: str


def wanted(message: Incoming, owner_id: str | None, channel_id: str | None) -> bool:
    """Only the owner is answered, in a direct message or in the one chosen channel. Nobody else's words go
    any further than this check (in particular not to the language model)."""
    if not owner_id or message.from_bot or str(message.author_id) != owner_id:
        return False
    if not (message.direct or (channel_id and str(message.channel_id) == channel_id)):
        return False
    return bool(message.text.strip())


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Pieces of at most limit characters, cut at the latest paragraph, line, sentence or word break."""
    pieces = []
    rest = text.strip()
    while len(rest) > limit:
        cut = limit
        for mark in _BREAKS:
            found = rest.rfind(mark, 0, limit - len(mark) + 1)
            if found >= limit // 2:                 # an early break would leave a very short message
                cut = found + len(mark)
                break
        pieces.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        pieces.append(rest)
    return pieces

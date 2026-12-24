"""Assemble LLM messages for one turn.

Layout is chosen for llama-server's prompt cache (cache_prompt=True reuses the longest common prefix):

  [system]   system.md + relationship directive + core examples (all languages)  <- identical every turn
  [history]  past turns as plain text, oldest trimmed first               <- grows, prefix stays the same
  [user]     <context> reply language / channel / time / memories / 0-2 similar examples </context> + words
                                                                           <- only this part changes

Everything that varies per turn lives in the last message, so each turn only the new tokens are
prefilled. Switching language does not change the system prompt either (every language's core
examples are always in it). History is stored without the context block (see Conversation).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from .fewshot import select_examples
from .language import LANG_NAMES, LanguageState
from .loader import Example, Persona

_EXPLAIN = re.compile(
    r"教えて|説明|なんで|なぜ|どうして|仕組み|違いは|とは[？?]|やり方|"
    r"\bexplain\b|\bhow (?:does|do|can|to)\b|\bwhy\b|\bwhat is\b|\bwhat's the difference\b|\bteach me\b|"
    r"为什么|怎么|解释|是什么|教我", re.I)


def estimate_tokens(text: str) -> int:
    """Rough count without a tokenizer: CJK ~1 token/char, other text ~1 token/4 chars."""
    cjk = sum(1 for c in text if "぀" <= c <= "ヿ" or "一" <= c <= "鿿")
    return cjk + (len(text) - cjk + 3) // 4


def _example_line(e: Example) -> str:
    return f"User: {e.user}\nYou: {e.reply}"


_NO_NAME = "You have no name yet. Never make one up; if asked, brush it off casually."


def _with_identity(persona: Persona) -> str:
    """The core prompt with the name and form of address set in the profile (unset ones change nothing)."""
    profile = persona.profile.get("profile") or {}
    system = persona.system
    if profile.get("name"):
        line = f"Your name is {profile['name']}."
        system = system.replace(_NO_NAME, line) if _NO_NAME in system else f"{system}\n\n{line}"
    if profile.get("user_address"):
        system += f"\n\nWhen you address the user by name, call them 「{profile['user_address']}」, and only rarely."
    return system


def build_system_prompt(persona: Persona) -> str:
    parts = [_with_identity(persona)]
    if persona.stage_directive:
        parts.append(persona.stage_directive)
    core = persona.core_examples
    if core:
        lines = "\n".join(_example_line(e) for e in core)
        parts.append("Example lines showing your voice (style reference only; these conversations never happened):\n"
                     + lines)
    return "\n\n".join(parts)


PAD_TARGET_TOKENS = 1400   # estimated; the API reports the real count in usage.prompt_tokens


def padded_system(builder: "PromptBuilder") -> str:
    """The system prompt + extra (non-core) example lines until it is safely over the 1,024-token minimum
    for OpenAI prompt caching (candidates with pad_system)."""
    pool = [e for e in builder.persona.examples if not e.core]
    order = [lg for lg in LANG_NAMES if any(e.lang == lg for e in pool)]     # taken in turn: ja, en, zh
    by_lang = {lg: [e for e in pool if e.lang == lg] for lg in order}
    lines: list[str] = []
    text = builder.system
    i = 0
    while estimate_tokens(text) < PAD_TARGET_TOKENS and any(by_lang.values()):
        lg = order[i % len(order)]
        if by_lang[lg]:
            lines.append(_example_line(by_lang[lg].pop(0)))
            text = builder.system + "\n\nMore example lines (style reference only):\n" + "\n".join(lines)
        i += 1
    return text


@dataclass
class Turn:
    role: str          # "user" | "assistant"
    content: str       # plain text (assistant: display text after cleanup)


@dataclass
class PromptBundle:
    messages: list[dict]
    lang: str
    max_tokens: int
    examples: list[Example] = field(default_factory=list)
    explain: bool = False


class PromptBuilder:
    def __init__(self, persona: Persona, *, history_tokens: int = 1200, dynamic_examples: int = 2) -> None:
        self.persona = persona
        self.system = build_system_prompt(persona)
        self.history_tokens = history_tokens
        self.dynamic_examples = dynamic_examples

    def trim_history(self, history: list[Turn]) -> list[Turn]:
        kept: list[Turn] = []
        used = 0
        for t in reversed(history):
            n = estimate_tokens(t.content) + 4
            if kept and used + n > self.history_tokens:
                break
            kept.append(t)
            used += n
        kept.reverse()
        while kept and kept[0].role != "user":  # chat templates expect user first
            kept.pop(0)
        return kept

    def context_block(self, lang: str, memories: list[str] | None, examples: list[Example],
                      channel: str = "voice", now: datetime | None = None, music: str | None = None,
                      transcribed: bool = False) -> str:
        """channel: "voice" (read aloud, the application) or "text" (a chat app).
        music: what came of a music command in the user's words (companion.music.service)."""
        lines = ["<context>", f"Reply language: {LANG_NAMES.get(lang, lang)}.", f"Channel: {channel}."]
        if transcribed:
            lines.append("Speech recognition can mishear similar sounds. Use recent dialogue to infer clear "
                         "intent. Never guess names, numbers, dates, negation or commands. If unclear, ask "
                         "only about the uncertain detail before acting.")
        if now:
            lines.append(f"Local time: {now:%H:%M}.")
        if memories is not None:
            lines.append("What you remember about the user:" if not memories else
                         "What you remember about the user (bring it up only when it fits; like a friend, "
                         "rarely say their name):")
            lines += [f"- {m}" for m in memories] or ["- (nothing relevant to this)"]
        if examples:
            lines.append("Similar lines in your voice:")
            lines += [_example_line(e) for e in examples]
        if music:                       # last, next to the words it answers
            lines.append(music)
        lines.append("</context>")
        return "\n".join(lines)

    def build(self, history: list[Turn], user_text: str, lang: str,
              memories: list[str] | None = None, summary: str | None = None, channel: str = "voice",
              now: datetime | None = None, music: str | None = None, transcribed: bool = False) -> PromptBundle:
        examples = select_examples(self.persona, user_text, lang, k=self.dynamic_examples)
        explain = bool(_EXPLAIN.search(user_text))
        gen = self.persona.generation
        max_tokens = int(gen.get("max_tokens_explain" if explain else "max_tokens_chat", 4000))
        msgs = [{"role": "system", "content": self.system}]
        if summary:  # changes only when older turns are summarised, so the cached prefix mostly survives
            msgs.append({"role": "system", "content": "Earlier in your conversation with the user (summary):\n"
                         + summary})
        msgs += [{"role": t.role, "content": t.content} for t in self.trim_history(history)]
        context = self.context_block(lang, memories, examples, channel, now, music, transcribed)
        msgs.append({"role": "user", "content": context + "\n" + user_text})
        return PromptBundle(msgs, lang, max_tokens, examples, explain)


class Conversation:
    """Holds history + language state for one session. Memory retrieval is passed in per turn."""

    def __init__(self, persona: Persona, **kw) -> None:
        self.builder = PromptBuilder(persona, **kw)
        self.lang = LanguageState()
        self.history: list[Turn] = []

    def prepare(self, user_text: str, memories: list[str] | None = None, channel: str = "voice",
                now: datetime | None = None) -> PromptBundle:
        lang = self.lang.resolve(user_text)
        return self.builder.build(self.history, user_text, lang, memories, channel=channel, now=now)

    def commit(self, user_text: str, reply_display: str) -> None:
        self.history.append(Turn("user", user_text))
        self.history.append(Turn("assistant", reply_display))

"""Turn a stretch of conversation into candidate long-term memories (spec 6.5)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..llm.targets import ChatModel
from ..persona import detect_lang
from ..persona.language import LANG_NAMES
from ..store import Message
from .jsonutil import BadReply, parse_object

# "diary" memories are written by companion.chat.summary, never extracted
KINDS = ("profile", "preference", "event", "plan", "relationship")

EXTRACT_SYSTEM = """You extract long-term memories about the USER from a conversation between the USER and an AI companion.
Store only facts that are useful in future conversations: the user's name, job, family, pets, likes/dislikes,
health, habits, hobbies, what they are learning or working on, things that happened to them, plans, dates,
promises.
Rules:
- Only facts about the USER that the USER stated as true. Ignore the assistant's own statements and guesses,
  jokes, hypotheticals ("if I won the lottery...") and undecided maybes ("I might get a dog someday, not sure").
- Do not store requests, greetings, passing small talk or what the user asked the companion about.
- One fact per item, one short sentence that still makes sense on its own later.
- Write every "content" in {language}, whatever the facts are about.
- type: profile (name, job, where they live, lasting facts), preference (likes, dislikes, things to avoid),
  event (something that happened), plan (something planned or promised), relationship (how the user and the
  companion relate: nicknames, in-jokes, how to address the user).
- importance: 1 (trivia) to 5 (core identity).
- Appointments, exams, deadlines and other coming occasions (including other people's that the user takes
  part in) are always worth keeping, however small: type "plan", one item each.
- due_date: for plans with a date that can be worked out, YYYY-MM-DD, resolving words like "Tuesday" or
  "next Friday" from today's date; otherwise null.
Today is {today} ({weekday}).
Return JSON: {{"memories": [{{"type": "...", "content": "...", "importance": 3, "due_date": null}}]}}
(an empty list if there is nothing worth keeping)."""

REMEMBER_NOTE = """
The user has just explicitly asked you to remember something. Store what they asked to be remembered, even if
it seems minor or uncertain, with importance 4 or higher."""

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass
class Candidate:
    kind: str
    content: str
    importance: int
    due_date: str | None = None


def conversation_language(messages: list[Message], fallback: str = "ja") -> str:
    """The language most of the USER's text is written in (memories are written in it)."""
    weight: dict[str, int] = {}
    for m in messages:
        if m.role == "user":
            lang = detect_lang(m.content) or m.lang
            weight[lang] = weight.get(lang, 0) + len(m.content)
    return max(weight, key=weight.get) if weight else fallback


def _valid_date(value: object) -> str | None:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return None


def parse_candidates(text: str) -> list[Candidate]:
    items = parse_object(text).get("memories")
    if not isinstance(items, list):
        raise BadReply('the reply has no "memories" list')
    out = []
    for m in items:
        if not isinstance(m, dict) or not str(m.get("content") or "").strip():
            continue
        kind = str(m.get("type") or "").strip().lower()
        try:
            importance = int(m.get("importance", 3))
        except (TypeError, ValueError):
            importance = 3
        out.append(Candidate(kind if kind in KINDS else "event", str(m["content"]).strip(),
                             min(5, max(1, importance)), _valid_date(m.get("due_date"))))
    return out


def extract(model: ChatModel, messages: list[Message], today: date, explicit: bool = False,
            lang: str | None = None) -> list[Candidate]:
    if not any(m.role == "user" for m in messages):
        return []
    lang = lang or conversation_language(messages)
    system = EXTRACT_SYSTEM.format(language=LANG_NAMES.get(lang, lang), today=today.isoformat(),
                                   weekday=_WEEKDAYS[today.weekday()])
    if explicit:
        system += REMEMBER_NOTE
    convo = "\n".join(f"{'USER' if m.role == 'user' else 'ASSISTANT'}: {m.content}" for m in messages)
    reply = model.complete([{"role": "system", "content": system}, {"role": "user", "content": convo}],
                           max_tokens=800, temperature=0.2, json_mode=True)
    return parse_candidates(reply)

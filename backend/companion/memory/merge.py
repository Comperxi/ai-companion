"""Fit new candidates into the existing memories: add, skip as duplicate, or update (keeping the old text)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from ..llm.targets import ChatModel
from ..store import Memory, Store
from .embed import Embedder
from .extract import Candidate
from .jsonutil import BadReply, parse_object

MERGE_SYSTEM = """You maintain an AI companion's memory about its user. For each NEW item you get the most similar
EXISTING memories. Decide one action per new item:
- "new": it is a different fact; keep both.
- "duplicate": an existing memory already says this; nothing to add. Give its id as "target".
- "update": it changes or extends an existing memory so that the old sentence is now outdated or incomplete
  (a plan moved, a preference reversed, "has one cat, Mike" + "got another cat, Kuro" -> "has two cats, Mike
  and Kuro"). Give that id as "target" and as "content" one sentence stating the whole current fact, in the
  same language.
Facts about unrelated people, things or occasions are "new", even when the wording is alike.
Return JSON: {"decisions": [{"item": 0, "action": "new", "target": null, "content": null}]}"""


@dataclass
class MergeReport:
    added: int = 0
    updated: int = 0
    duplicates: int = 0


def _norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def _ask(model: ChatModel, items: list[tuple[int, Candidate, list[Memory]]]) -> dict[int, dict]:
    blocks = []
    for index, cand, near in items:
        existing = "\n".join(f"  id {m.id} [{m.kind}] {m.content}" for m in near)
        blocks.append(f"NEW item {index} [{cand.kind}] {cand.content}\nEXISTING:\n{existing}")
    reply = model.complete([{"role": "system", "content": MERGE_SYSTEM},
                            {"role": "user", "content": "\n\n".join(blocks)}],
                           max_tokens=600, temperature=0.0, json_mode=True)
    decisions = parse_object(reply).get("decisions")
    if not isinstance(decisions, list):
        raise BadReply('the reply has no "decisions" list')
    return {d["item"]: d for d in decisions if isinstance(d, dict) and isinstance(d.get("item"), int)}


def merge(store: Store, embedder: Embedder, model: ChatModel, candidates: list[Candidate], lang: str,
          source_ids: list[int], threshold: float) -> MergeReport:
    report = MergeReport()
    unique: dict[str, Candidate] = {}
    for c in candidates:
        unique.setdefault(_norm(c.content), c)
    existing = {_norm(m.content): m for m in store.memories()}
    fresh: list[Candidate] = []
    for key, cand in unique.items():
        if key in existing:                                  # word for word: no need to ask the model
            store.touch_memory(existing[key].id, source_ids)
            report.duplicates += 1
        else:
            fresh.append(cand)
    if not fresh:
        return report

    vectors = embedder.encode_passages([c.content for c in fresh])
    similar: list[tuple[int, Candidate, list[Memory]]] = []
    for i, (cand, vec) in enumerate(zip(fresh, vectors)):
        near = [m for m, sim in store.search_memories(vec, 3, exclude_kinds=("diary",)) if sim >= threshold]
        if near:
            similar.append((i, cand, near))
    decisions = _ask(model, similar) if similar else {}
    allowed = {i: {m.id for m in near} for i, _, near in similar}

    for i, (cand, vec) in enumerate(zip(fresh, vectors)):
        d = decisions.get(i) or {}
        action, target = d.get("action"), d.get("target")
        old = store.get_memory(target) if target in allowed.get(i, set()) else None
        if old and action == "duplicate":
            store.touch_memory(old.id, source_ids)
            report.duplicates += 1
            continue
        content, vector, importance = cand.content, vec, cand.importance
        if old and action == "update":
            content = str(d.get("content") or "").strip() or cand.content
            if content != cand.content:
                vector = embedder.encode_passages([content])[0]
            importance = max(importance, old.importance)
        sources = sorted(set(source_ids) | set(old.source_ids if old and action == "update" else ()))
        new_id = store.add_memory(cand.kind, content, lang, importance, cand.due_date, sources, vector)
        if old and action == "update":
            store.replace_memory(old.id, new_id)
            report.updated += 1
        else:
            report.added += 1
    return report

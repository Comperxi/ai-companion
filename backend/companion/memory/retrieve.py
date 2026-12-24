"""Choose the memories that go into the prompt for one turn (spec 6.5)."""
from __future__ import annotations

from datetime import date

from ..config import MemoryConfig
from ..persona import estimate_tokens
from ..store import Memory, Store
from .embed import Embedder

ALWAYS = ("profile", "relationship")   # included every turn, within memory.always_tokens
_CANDIDATES = 20                       # similarity hits that are re-ranked with importance and dates
_DUE_SLOTS = 2                         # of top_k, reserved for plans due from yesterday to the day after tomorrow


def score(m: Memory, similarity: float, today: date) -> float:
    value = similarity + 0.02 * (m.importance - 3)
    try:
        age = (today - date.fromisoformat(m.updated_at[:10])).days
        value += 0.02 * max(0.0, 1 - age / 60)                       # recent memories, fading over two months
    except ValueError:
        pass
    if m.kind == "plan" and m.due_date and -1 <= _days_until(m, today) <= 7:   # coming up (or just passed)
        value += 0.05
    return value


def _days_until(m: Memory, today: date) -> int:
    return (date.fromisoformat(m.due_date) - today).days


def describe(m: Memory) -> str:
    if m.kind == "plan" and m.due_date:
        return f"{m.content} (date: {m.due_date}; noted {m.created_at[:10]})"
    if m.kind in ("plan", "event"):
        return f"{m.content} (noted {m.created_at[:10]})"
    if m.kind == "diary":
        return f"Diary of {m.due_date or m.created_at[:10]}: {m.content}"
    return m.content


def select(store: Store, embedder: Embedder, query: str, config: MemoryConfig, today: date) -> list[Memory]:
    """While the embedding model is still loading (ready is False) the similarity search is skipped, so the
    first reply after start-up does not wait for it."""
    chosen: list[Memory] = []
    used = 0
    for m in sorted(store.memories(ALWAYS), key=lambda m: (m.importance, m.updated_at), reverse=True):
        cost = estimate_tokens(m.content) + 2
        if used + cost <= config.always_tokens:
            chosen.append(m)
            used += cost
    # plans that are due now get a place even when the words do not match
    due = sorted((m for m in store.memories(("plan",)) if m.due_date and -1 <= _days_until(m, today) <= 2),
                 key=lambda m: (m.due_date, -m.importance))[:min(_DUE_SLOTS, config.top_k)]
    taken = {m.id for m in chosen} | {m.id for m in due}
    if not getattr(embedder, "ready", True):
        return chosen + due
    hits = [(m, sim) for m, sim in store.search_memories(embedder.encode_query(query), _CANDIDATES)
            if m.id not in taken and sim >= config.min_similarity]
    ranked = sorted(hits, key=lambda x: score(x[0], x[1], today), reverse=True)
    return chosen + due + [m for m, _ in ranked[:config.top_k - len(due)]]

"""LLM candidates from the config -> a ready-to-use chat model.

Candidates come from config/llm.yaml for chat and config/phase0.yaml for benchmarks.
"""
from __future__ import annotations

import os
from typing import Iterator

import httpx

from .client import LLMTarget, StreamEvent, chat, stream_chat

# options that only make sense for the latency-critical conversation request
CHAT_ONLY = ("service_tier", "prompt_cache_key")
# The user is waiting for a reply from the API: silence this long means the request is stuck. Measured over two
# hours: first token p99 1.6 s, slowest 3.5 s, and one request that sent nothing for 60 s.
API_STALL_S = 8.0


def llm_candidate(cfg: dict, name: str) -> dict:
    for c in cfg["llm"]["candidates"]:
        if c["name"] == name:
            return c
    raise KeyError(f"unknown llm candidate {name}")


def missing_api_key(cand: dict) -> str | None:
    """None if an API candidate has its key (or the candidate is local), else the reason."""
    if cand.get("backend") != "openai":
        return None
    env = cand.get("api_key_env", "OPENAI_API_KEY")
    return None if os.environ.get(env) else f"{env} is not set"


def api_target(cand: dict) -> LLMTarget:
    return LLMTarget(url=cand.get("base_url", "https://api.openai.com").rstrip("/"), backend="openai",
                     model=cand["model"], api_key_env=cand.get("api_key_env", "OPENAI_API_KEY"),
                     params=dict(cand.get("params") or {}))


class ChatModel:
    """What the application needs from an LLM: a streamed reply, and one-shot text / JSON for background work."""

    def __init__(self, name: str, target: LLMTarget, temperature: float = 0.8, extra: dict | None = None,
                 timeout: float = 60.0, stall_timeout: float | None = None) -> None:
        self.name = name
        self.target = target
        self.temperature = temperature
        self.extra = dict(extra or {})
        self.timeout = timeout
        self.stall_timeout = stall_timeout or timeout      # for the streamed reply only

    @classmethod
    def from_candidate(cls, cfg: dict, name: str, url: str | None = None) -> "ChatModel":
        """url overrides the address; local candidates default to a llama-server already running."""
        cand = llm_candidate(cfg, name)
        if cand.get("backend") == "openai":
            target = api_target(cand)
        else:
            target = LLMTarget(url=f"http://127.0.0.1:{cfg['llm']['port']}")
        if url:
            target.url = url.rstrip("/")
        extra = dict(cand.get("sampling") or {})
        extra.update(cand.get("request_extra") or {})
        temperature = extra.pop("temperature", 0.8)
        stall = API_STALL_S if target.backend == "openai" else None      # a local model may be slow to start
        return cls(name, target, temperature, extra, stall_timeout=stall)

    def stream(self, messages: list[dict], max_tokens: int) -> Iterator[str]:
        """The reply as it arrives. A request that fails or stalls before any of it has arrived is made
        once more."""
        for last_try in (False, True):
            received = False
            try:
                for item in stream_chat(self.target, messages, max_tokens=max_tokens,
                                        temperature=self.temperature, extra=self.extra or None,
                                        timeout=self.stall_timeout):
                    if isinstance(item, StreamEvent):
                        received = True
                        yield item.delta
                return
            except httpx.TransportError:                   # timeouts and dropped or refused connections
                if received or last_try:
                    raise

    def complete(self, messages: list[dict], max_tokens: int = 800, temperature: float = 0.2,
                 json_mode: bool = False) -> str:
        extra = {k: v for k, v in self.extra.items() if k not in CHAT_ONLY}
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
        return chat(self.target, messages, max_tokens=max_tokens, temperature=temperature, extra=extra or None,
                    timeout=self.timeout).text

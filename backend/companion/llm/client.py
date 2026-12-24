"""Streaming chat client for OpenAI-compatible APIs.

Two backends share one code path:
- "llama"  : local llama-server (default; a plain base URL string still works everywhere)
- "openai" : OpenAI API (e.g. gpt-6-luna). Pass an LLMTarget with backend="openai".

llama-only options (cache_prompt, chat_template_kwargs, top_k, min_p, repeat_penalty...) are not sent to
OpenAI. If OpenAI rejects a parameter as unsupported (HTTP 400 naming the param), it is dropped, the
request is retried once, and the target remembers not to send it again.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Iterator

import httpx

# llama-server-only options; everything else in `extra` is passed through to OpenAI as-is
# (service_tier, prompt_cache_key, reasoning_effort, response_format, seed, ...)
LLAMA_ONLY = {"cache_prompt", "chat_template_kwargs", "top_k", "min_p", "repeat_penalty", "repeat_last_n",
              "typical_p", "tfs_z", "mirostat", "mirostat_tau", "mirostat_eta", "n_probs", "id_slot",
              "dry_multiplier", "dry_base", "dry_allowed_length", "xtc_probability", "xtc_threshold", "samplers"}


@dataclass
class LLMTarget:
    url: str
    backend: str = "llama"                 # "llama" | "openai"
    model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    params: dict = field(default_factory=dict)   # always sent (e.g. reasoning_effort)
    dropped: set = field(default_factory=set)    # params the server rejected

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)

    def __str__(self) -> str:  # never includes the key
        return f"{self.backend}:{self.model or ''}@{self.url}"


@dataclass
class StreamEvent:
    t: float          # seconds since request start
    delta: str


@dataclass
class ChatResult:
    text: str = ""
    ttft_s: float | None = None          # first non-empty content token
    total_s: float = 0.0
    n_tokens: int = 0                    # from server usage/timings if available
    events: list[StreamEvent] = field(default_factory=list)
    usage: dict = field(default_factory=dict)   # last usage object (OpenAI: cached/reasoning token details)
    service_tier: str | None = None      # OpenAI: tier that actually served the request (default / fast / ...)

    @property
    def reasoning_tokens(self) -> int | None:
        return (self.usage.get("completion_tokens_details") or {}).get("reasoning_tokens")

    @property
    def cached_tokens(self) -> int | None:
        return (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens")

    @property
    def decode_tok_per_s(self) -> float | None:
        if self.ttft_s is None or self.n_tokens < 2:
            return None
        dt = self.total_s - self.ttft_s
        return (self.n_tokens - 1) / dt if dt > 0 else None


class UnsupportedParam(Exception):
    def __init__(self, param: str) -> None:
        super().__init__(param)
        self.param = param


def as_target(t: str | LLMTarget) -> LLMTarget:
    return t if isinstance(t, LLMTarget) else LLMTarget(url=str(t))


def build_request(target: LLMTarget, messages: list[dict], max_tokens: int, temperature: float,
                  extra: dict | None) -> tuple[dict, dict]:
    """Returns (body, headers) for the target's backend."""
    if target.backend == "openai":
        body: dict = {"model": target.model, "messages": messages, "stream": True,
                      "stream_options": {"include_usage": True},
                      "max_completion_tokens": max_tokens, "temperature": temperature}
        body.update(target.params)
        for k, v in (extra or {}).items():
            if k not in LLAMA_ONLY:
                body[k] = v
        for k in target.dropped:
            body.pop(k, None)
        key = target.api_key
        if not key:
            raise RuntimeError(f"{target.api_key_env} is not set (OpenAI API key)")
        return body, {"Authorization": f"Bearer {key}"}
    body = {
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "cache_prompt": True,
        # Qwen3/Qwen3.5/Gemma 4 templates: make sure thinking is off.
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    if target.model:
        body["model"] = target.model
    body.update(target.params)
    if extra:
        body.update(extra)
    return body, {}


def _unsupported_param(r: httpx.Response) -> str | None:
    if r.status_code != 400:
        return None
    try:
        err = json.loads(r.read()).get("error") or {}
    except (ValueError, AttributeError):
        return None
    param = err.get("param")
    msg = str(err.get("message", "")).lower()
    if param and ("unsupported" in msg or "not supported" in msg or err.get("code") in
                  ("unsupported_parameter", "unsupported_value")):
        return str(param)
    return None


def _stream_once(client: httpx.Client, target: LLMTarget, body: dict, headers: dict,
                 res: ChatResult, t0: float) -> Iterator[StreamEvent]:
    with client.stream("POST", f"{target.url}/v1/chat/completions", json=body, headers=headers) as r:
        if target.backend == "openai":
            p = _unsupported_param(r)
            if p:
                raise UnsupportedParam(p)
        if r.status_code >= 400:
            r.read()
            detail = r.text[:300].replace(target.api_key or "\0", "***")
            raise httpx.HTTPStatusError(f"{r.status_code} from {target}: {detail}", request=r.request, response=r)
        for line in r.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            usage = obj.get("usage")
            if usage:
                res.usage = usage
                if usage.get("completion_tokens"):
                    res.n_tokens = int(usage["completion_tokens"])
            if obj.get("service_tier"):
                res.service_tier = obj["service_tier"]
            for ch in obj.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content") or ""
                if delta:
                    now = time.perf_counter() - t0
                    if res.ttft_s is None:
                        res.ttft_s = now
                    ev = StreamEvent(now, delta)
                    res.events.append(ev)
                    res.text += delta
                    yield ev
        else:
            raise RuntimeError("LLM stream ended before [DONE]")


def stream_chat(
    base_url: str | LLMTarget,
    messages: list[dict],
    *,
    max_tokens: int = 160,
    temperature: float = 0.7,
    extra: dict | None = None,
    timeout: float = 120.0,
    client: httpx.Client | None = None,
) -> Iterator[StreamEvent | ChatResult]:
    """Yields StreamEvent per content delta, then a final ChatResult."""
    target = as_target(base_url)
    own = client is None
    client = client or httpx.Client(timeout=timeout)
    res = ChatResult()
    t0 = time.perf_counter()
    try:
        for _attempt in range(4):
            body, headers = build_request(target, messages, max_tokens, temperature, extra)
            try:
                yield from _stream_once(client, target, body, headers, res, t0)
                break
            except UnsupportedParam as e:
                if e.param in target.dropped or res.events or _attempt == 3:
                    raise RuntimeError(f"{target} rejected parameter {e.param!r}") from None
                target.dropped.add(e.param)       # retry without it
    finally:
        if own:
            client.close()
    res.total_s = time.perf_counter() - t0
    if not res.n_tokens:
        res.n_tokens = len(res.events)  # fallback: ~1 delta per token
    yield res


def chat(base_url: str | LLMTarget, messages: list[dict], **kw) -> ChatResult:
    result = None
    for item in stream_chat(base_url, messages, **kw):
        if isinstance(item, ChatResult):
            result = item
    assert result is not None
    return result

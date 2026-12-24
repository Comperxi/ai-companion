"""One active backend per session; never fall back to another provider."""
from contextlib import AbstractContextManager, ExitStack
from typing import Iterator

from .client import LLMTarget, StreamEvent, stream_chat
from .endpoints import llm_endpoint


class LLMManager(AbstractContextManager):
    def __init__(self, config: dict):
        self.config = config
        self.models = {model["name"]: model for model in config["llm"]["candidates"]}
        self.active: str | None = None
        self.target: LLMTarget | None = None
        self._stack = ExitStack()

    def close(self) -> None:
        self.active = None
        self.target = None
        self._stack.close()

    def __exit__(self, *exc):
        self.close()

    def switch(self, name: str) -> None:
        self.close()
        if name not in self.models:
            raise ValueError("未登録のモデルです。/llm list で確認してください")
        self.target = self._stack.enter_context(llm_endpoint(self.config, self.models[name]))
        self.active = name

    def stream(self, messages: list[dict], max_tokens: int) -> Iterator[str]:
        if not self.active or not self.target:
            raise RuntimeError("LLM未選択。/help で選択方法を確認してください")
        sampling = dict(self.models[self.active].get("sampling", {}))
        events = stream_chat(self.target, messages, max_tokens=min(max_tokens, self.config["max_tokens"]),
                             temperature=sampling.pop("temperature", 0.7), extra=sampling)
        for event in events:
            if isinstance(event, StreamEvent):
                yield event.delta

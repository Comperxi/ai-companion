"""Session boundary for the persona, language state and backend."""
from copy import copy
from typing import Iterator

from .llm.delegation import BackgroundTask, MARKER
from .llm.routing import front_stream
from .llm.manager import LLMManager
from .persona import Conversation, Persona, Turn, clean_display


class ChatSession:
    def __init__(self, manager: LLMManager, persona: Persona):
        self.manager = manager
        self.back = BackgroundTask(manager.config)
        self.persona = persona
        self.reset()

    def close(self) -> None:
        self.back.close()

    def reset(self) -> None:
        self.back.discard = True
        self._placeholder: Turn | None = None
        self.conversation = Conversation(self.persona)

    def switch(self, name: str) -> None:
        self.back.ensure_idle()
        if (not self.manager.config["share_context_with_api"]
                and self.manager.models[name]["backend"] == "local" and self.back.manager.active):
            if self.back.manager.models[self.back.manager.active]["backend"] == "openai":
                self.back.manager.close()
        self.manager.switch(name)
        self.reset()

    def switch_back(self, name: str | None) -> None:
        self.back.ensure_idle()
        if name is None:
            self.back.manager.close()
        else:
            self.back.manager.switch(name)
        self.reset()

    def collect(self) -> str | None:
        answer = self.back.collect()
        if answer is not None and self._placeholder is not None:
            self._placeholder.content = answer
            self._placeholder = None
            self.conversation.history = self.conversation.builder.trim_history(self.conversation.history)
        return answer

    def reply(self, text: str, *, delegate: bool = False) -> Iterator[str]:
        pending = copy(self.conversation)
        pending.history = self.conversation.history.copy()
        pending.lang = copy(self.conversation.lang)
        prompt = pending.prepare(text)
        parts = []
        if not delegate:
            for delta in front_stream(self.manager, prompt.messages, prompt.max_tokens, text, self.back):
                if delta == MARKER:
                    delegate = True
                    break
                parts.append(delta)
                yield delta
        if delegate:
            self.back.submit(prompt.messages)
            reply = "バックに依頼しました。処理中も会話できます。"
        else:
            reply = clean_display("".join(parts))
        if not reply.strip():
            raise RuntimeError("応答が空です")
        pending.commit(text, reply)
        if delegate:
            self._placeholder = pending.history[-1]
        pending.history = pending.builder.trim_history(pending.history)
        self.conversation = pending
        if delegate:
            yield reply

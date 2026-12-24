"""A reply being generated: the LLM stream runs in its own thread, so the consumer can give up at any moment
and a request can be started before it is known whether it will be used (speculative execution)."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

_POLL_S = 0.02
_DONE = object()


class DeltaBuffer:
    def __init__(self, source: Iterator[str]) -> None:
        self._source = source
        self._queue: queue.Queue = queue.Queue()
        self._cancelled = threading.Event()
        threading.Thread(target=self._pull, daemon=True).start()

    def _pull(self) -> None:
        try:
            for delta in self._source:
                if self._cancelled.is_set():
                    break
                self._queue.put(delta)
            self._queue.put(_DONE)
        except BaseException as e:                       # handed to the consumer
            self._queue.put(e)
        finally:
            close = getattr(self._source, "close", None)
            if close:
                close()                                  # ends the HTTP request

    def cancel(self) -> None:
        """Stop at the next delta. A request still waiting for its first token ends when that arrives."""
        self._cancelled.set()

    def deltas(self, cancel: threading.Event | None = None) -> Iterator[str]:
        """Everything generated so far and to come; ends early (without error) once cancel is set."""
        try:
            while not (cancel and cancel.is_set()):
                try:
                    item = self._queue.get(timeout=_POLL_S)  # a timeout keeps Ctrl+C working on Windows
                except queue.Empty:
                    continue
                if item is _DONE:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.cancel()


@dataclass
class Draft:
    """A reply started for a text the user may not have finished saying. Nothing is stored until used."""
    user_text: str
    memories: list[str] | None
    messages: list[dict]           # the prompt it was generated from; it is only used if that still holds
    buffer: DeltaBuffer
    now: datetime | None = None    # the time given in that prompt

    def cancel(self) -> None:
        self.buffer.cancel()

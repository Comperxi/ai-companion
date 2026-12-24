"""Run a blocking chunk generator in its own thread and hand the chunks to an async response.

The thread owns the GPU lock and checks a stop flag between chunks, so a client that goes away (barge-in)
frees the worker within one chunk. Handing a sync generator to StreamingResponse does not do that: it is
left suspended inside the lock and every later request waits for it.

All requests run on the same thread. A new thread per request leaked about 12 MB each time in the TTS worker
(per-thread buffers of the numeric libraries are never given back).
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator, Callable, Iterator

_END = object()
_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="synthesis")


class Relay:
    def __init__(self, produce: Callable[[], Iterator[bytes]], lock: threading.Lock) -> None:
        self.produce = produce
        self.lock = lock
        self.stopped = threading.Event()

    def stop(self) -> None:
        self.stopped.set()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def put(item) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:                    # the server is shutting down
                self.stop()

        def run() -> None:
            try:
                with self.lock:
                    if self.stopped.is_set():       # gone while waiting for its turn
                        return
                    chunks = self.produce()
                    try:
                        for chunk in chunks:
                            if self.stopped.is_set():
                                break
                            put(chunk)
                    finally:
                        close = getattr(chunks, "close", None)
                        if close:
                            close()
            except BaseException as e:
                put(e)
            finally:
                put(_END)

        _THREAD.submit(run)
        try:
            while (item := await queue.get()) is not _END:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.stop()

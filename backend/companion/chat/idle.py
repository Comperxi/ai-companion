"""Run background work after the user has been quiet for a while (spec 6.5: memory extraction)."""
from __future__ import annotations

import threading
from typing import Callable


class IdleRunner:
    def __init__(self, delay_s: float, task: Callable[[], object]) -> None:
        self.delay_s = delay_s
        self.task = task
        self._timer: threading.Timer | None = None
        self._running = threading.Lock()

    def poke(self) -> None:
        """(Re)start the countdown; call after every turn."""
        self.cancel()
        self._timer = threading.Timer(self.delay_s, self._run)
        self._timer.daemon = True
        self._timer.start()

    def cancel(self) -> None:
        """Stop the countdown. A task already running finishes in the background."""
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def wait(self) -> None:
        """Cancel, and wait for a task that is already running."""
        self.cancel()
        with self._running:
            pass

    def _run(self) -> None:
        if self._running.acquire(blocking=False):
            try:
                self.task()
            finally:
                self._running.release()

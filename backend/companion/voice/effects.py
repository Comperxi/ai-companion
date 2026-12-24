"""Speaking speed (without changing the pitch) and volume, applied to audio chunks as they stream."""
from __future__ import annotations

import numpy as np


class TimeStretch:
    """WSOLA: overlap-add of short windows, each picked near its ideal place so the waveform lines up.

    speed > 1 is faster. feed() returns what is ready; flush() the rest.
    """

    def __init__(self, sample_rate: int, speed: float, window_ms: float = 30.0, search_ms: float = 8.0) -> None:
        self.speed = float(speed)
        self.hop = max(1, int(sample_rate * window_ms / 2000))
        self.size = 2 * self.hop
        self.search = int(sample_rate * search_ms / 1000)
        self.window = np.hanning(self.size + 1)[:-1].astype(np.float32)       # sums to 1 at 50 % overlap
        self._buf = np.zeros(0, np.float32)
        self._dropped = 0                       # input samples already removed from the buffer
        self._frame = 0                         # output frames made so far
        self._tail: np.ndarray | None = None    # second half of the last window, still to be overlapped
        self._expect = 0                        # where the input would continue naturally

    def feed(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if self.speed == 1.0:
            return chunk
        self._buf = np.concatenate([self._buf, chunk])
        out = []
        while True:
            ideal = int(round(self._frame * self.hop * self.speed)) - self._dropped
            need = max(ideal + self.search + self.size, self._expect - self._dropped + self.size)
            if need > len(self._buf):
                break
            at = max(0, ideal)
            if self._tail is not None:
                # the best match for "what would have come next" within reach of the ideal position
                target = self._buf[self._expect - self._dropped:][:self.hop]
                lo = max(0, ideal - self.search)
                region = self._buf[lo: ideal + self.search + self.hop]
                if len(region) >= len(target):
                    at = lo + int(np.argmax(np.correlate(region, target, mode="valid")))
            piece = self._buf[at: at + self.size] * self.window
            head = piece[:self.hop]
            out.append(self._buf[at: at + self.hop].copy() if self._tail is None else head + self._tail)
            self._tail = piece[self.hop:]
            self._expect = self._dropped + at + self.hop
            self._frame += 1
            keep = min(int(round(self._frame * self.hop * self.speed)) - self.search, self._expect) - self._dropped
            if keep > 0:
                self._buf = self._buf[keep:]
                self._dropped += keep
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        if self.speed == 1.0:
            return np.zeros(0, np.float32)
        rest = self._buf[max(0, self._expect - self._dropped):]
        if self._tail is not None and len(rest):
            n = min(len(rest), self.hop)
            rest = rest.copy()
            rest[:n] = rest[:n] * self.window[:n] + self._tail[:n]
        elif self._tail is not None:
            rest = self._tail
        self._buf = np.zeros(0, np.float32)
        self._tail = None
        return rest.astype(np.float32)


def effects(chunks, sample_rate: int, speed: float = 1.0, volume: float = 1.0):
    """The chunks of one phrase with speed and volume applied. Closing this closes the source."""
    stretch = TimeStretch(sample_rate, speed)
    try:
        for chunk in chunks:
            out = stretch.feed(chunk)
            if len(out):
                yield np.clip(out * volume, -1.0, 1.0) if volume != 1.0 else out
        rest = stretch.flush()
        if len(rest):
            yield np.clip(rest * volume, -1.0, 1.0) if volume != 1.0 else rest
    finally:
        close = getattr(chunks, "close", None)
        if close:
            close()

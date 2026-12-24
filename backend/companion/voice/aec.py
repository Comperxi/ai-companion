"""Echo cancellation (WebRTC audio processing, as packaged in the livekit SDK).

The speaker side feeds what it plays to reference(); the microphone side passes each frame through process(),
which returns it with the companion's own voice removed. WebRTC works on 10 ms blocks, so both sides are
re-cut; the microphone output lags the input by up to one block.
"""
from __future__ import annotations

import threading

import numpy as np

from .vad import SAMPLE_RATE

BLOCK = SAMPLE_RATE // 100                    # 10 ms


def _to_int16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class EchoCanceller:
    def __init__(self, delay_ms: int = 40, noise_suppression: bool = False, warmup_s: float = 5.0) -> None:
        from livekit import rtc

        self._rtc = rtc
        self._apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=noise_suppression,
                                              high_pass_filter=True)
        self.delay_ms = delay_ms              # playback latency + capture latency; WebRTC refines it itself
        self.warmup_s = warmup_s
        self.heard_s = 0.0                    # how much playback the canceller has adapted to
        self._lock = threading.Lock()
        self._far = np.zeros(0, np.float32)
        self._near = np.zeros(0, np.float32)
        self._out = np.zeros(0, np.float32)

    def _frame(self, block: np.ndarray):
        return self._rtc.AudioFrame(_to_int16(block), SAMPLE_RATE, 1, len(block))

    def reference(self, samples: np.ndarray, sample_rate: int) -> None:
        """What is being sent to the speaker, any sample rate."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if sample_rate != SAMPLE_RATE:
            from scipy.signal import resample_poly

            g = np.gcd(sample_rate, SAMPLE_RATE)
            x = resample_poly(x, SAMPLE_RATE // g, sample_rate // g).astype(np.float32)
        with self._lock:
            self._far = np.concatenate([self._far, x])
            while len(self._far) >= BLOCK:
                block, self._far = self._far[:BLOCK], self._far[BLOCK:]
                self._apm.process_reverse_stream(self._frame(block))
                self.heard_s += BLOCK / SAMPLE_RATE

    @property
    def converged(self) -> bool:
        """In the first seconds of playback enough echo slips through to look like the user talking."""
        return self.heard_s >= self.warmup_s

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Microphone audio (16 kHz mono float) in, the same number of cleaned samples out."""
        with self._lock:
            self._near = np.concatenate([self._near, np.asarray(frame, dtype=np.float32).reshape(-1)])
            while len(self._near) >= BLOCK:
                block, self._near = self._near[:BLOCK], self._near[BLOCK:]
                f = self._frame(block)
                self._apm.set_stream_delay_ms(self.delay_ms)
                self._apm.process_stream(f)
                self._out = np.concatenate(
                    [self._out, np.frombuffer(f.data, dtype=np.int16).astype(np.float32) / 32767])
            n = len(frame)
            if len(self._out) < n:            # only at the very start: pad with silence
                self._out = np.concatenate([np.zeros(n - len(self._out), np.float32), self._out])
            out, self._out = self._out[:n], self._out[n:]
            return out

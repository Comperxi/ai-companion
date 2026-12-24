"""Cut a stream of microphone frames into utterances (Silero VAD on the CPU)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
FRAME = 512                                  # 32 ms, what Silero expects at 16 kHz
FRAME_MS = FRAME * 1000 / SAMPLE_RATE


@dataclass
class Utterance:
    audio: np.ndarray          # float32, 16 kHz mono, with a little audio before the first voiced frame
    end_time: float            # clock time at which the last voiced frame was captured
    speech_ms: float
    prefix_len: int = 0        # samples at the start carried over from a cancelled turn


class Segmenter:
    """prob(frame) -> speech probability. feed() returns an Utterance once the user has stopped talking."""

    def __init__(self, prob: Callable[[np.ndarray], float], *, threshold: float = 0.5, silence_ms: int = 300,
                 min_speech_ms: int = 250, max_s: float = 30.0, preroll_ms: int = 320, start_frames: int = 2,
                 speculate_ms: int = 0) -> None:
        self.prob = prob
        self.threshold = threshold
        self.silence_frames = max(1, math.ceil(silence_ms / FRAME_MS))
        self.min_speech_ms = min_speech_ms
        self.max_frames = int(max_s * 1000 / FRAME_MS)
        self.start_frames = start_frames
        # silence after which the utterance so far is offered for early recognition (0 = never)
        self.speculate_frames = math.ceil(speculate_ms / FRAME_MS) if speculate_ms else 0
        self._pre: deque[np.ndarray] = deque(maxlen=max(start_frames, round(preroll_ms / FRAME_MS)))
        self.reset()

    def reset(self) -> None:
        self.speaking = False
        self._frames: list[np.ndarray] = []
        self._run = self._quiet = self._voiced = 0
        self.last_voiced = 0.0
        self._pause: Utterance | None = None
        self._pre.clear()
        if hasattr(self.prob, "reset"):
            self.prob.reset()

    @property
    def voiced_ms(self) -> float:
        """Speech heard so far in the utterance being collected."""
        return self._voiced * FRAME_MS if self.speaking else 0.0

    def take_pause(self) -> Utterance | None:
        """The utterance as of a short pause (handed out once per pause). It has the same end_time as the
        final one if the user says nothing more."""
        pause, self._pause = self._pause, None
        return pause if pause and pause.speech_ms >= self.min_speech_ms else None

    def feed(self, frame: np.ndarray, t: float) -> Utterance | None:
        p = self.prob(frame)
        if not self.speaking:
            self._pre.append(frame)
            self._run = self._run + 1 if p >= self.threshold else 0
            if self._run >= self.start_frames:
                self.speaking = True
                self._frames = list(self._pre)
                self._voiced, self._quiet, self.last_voiced = self._run, 0, t
            return None
        self._frames.append(frame)
        if p >= self.threshold - 0.15:                  # lower bar to stay in speech than to enter it
            self._voiced += 1
            self._quiet, self.last_voiced = 0, t
        else:
            self._quiet += 1
            if self._quiet == self.speculate_frames < self.silence_frames:
                self._pause = Utterance(np.concatenate(self._frames), self.last_voiced, self._voiced * FRAME_MS)
        if self._quiet < self.silence_frames and len(self._frames) < self.max_frames:
            return None
        speech_ms = self._voiced * FRAME_MS
        done = Utterance(np.concatenate(self._frames), self.last_voiced, speech_ms)
        self.reset()
        return done if speech_ms >= self.min_speech_ms else None     # a cough or a click is not a turn


class SileroProb:
    def __init__(self) -> None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        self._torch = torch
        self._model = load_silero_vad(onnx=True)

    def __call__(self, frame: np.ndarray) -> float:
        return float(self._model(self._torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)),
                                 SAMPLE_RATE).item())

    def reset(self) -> None:
        self._model.reset_states()

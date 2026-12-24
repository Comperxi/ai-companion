"""Microphone and speaker (sounddevice, WASAPI shared mode), following the Windows default devices."""
from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .vad import FRAME, SAMPLE_RATE


def default_device_ids() -> tuple[str | None, str | None]:
    """Windows' current default (microphone, speaker) endpoint ids; None where there is none."""
    def ident(getter) -> str | None:
        try:
            device = getter()
            return None if device is None else (device.GetId() if hasattr(device, "GetId") else device.id)
        except Exception:
            return None

    try:
        from pycaw.pycaw import AudioUtilities
    except Exception:
        return None, None
    return ident(AudioUtilities.GetMicrophone), ident(AudioUtilities.GetSpeakers)


class DeviceWatcher:
    """changed() is True once after the default microphone or speaker was switched."""

    def __init__(self, ids: Callable[[], tuple] = default_device_ids, interval_s: float = 2.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.ids, self.interval_s, self.clock = ids, interval_s, clock
        self._last = ids()
        self._checked = clock()

    def changed(self) -> bool:
        if self.clock() - self._checked < self.interval_s:
            return False
        self._checked = self.clock()
        now = self.ids()
        different, self._last = now != self._last, now
        return different


def refresh_portaudio() -> None:
    """PortAudio reads the device list once; re-initialise to see the new default. Close streams first."""
    import sounddevice as sd

    sd._terminate()
    sd._initialize()


_com = threading.local()


def _init_com() -> None:
    """Windows starts a WASAPI stream only on a thread that has initialised COM. PortAudio does that for the
    thread that loaded it, which need not be the one opening the stream; the failure then carries whatever
    error PortAudio saw last (e.g. AUDCLNT_E_UNSUPPORTED_FORMAT)."""
    if sys.platform == "win32" and not getattr(_com, "done", False):
        import ctypes

        # single-threaded apartment, as PortAudio and comtypes ask for; "already initialised" is fine too
        ctypes.windll.ole32.CoInitializeEx(None, 2)
        _com.done = True


def _device(kind: str, chosen: int | None) -> tuple[int | None, object | None]:
    """(device index, stream settings) for the chosen device, or for the Windows default if None.

    A WASAPI device only accepts our sample rate when Windows is told to convert.
    """
    import sounddevice as sd

    apis = sd.query_hostapis()
    if chosen is not None:
        wasapi = "WASAPI" in apis[sd.query_devices(chosen)["hostapi"]]["name"]
        return chosen, sd.WasapiSettings(auto_convert=True) if wasapi else None
    for api in apis:
        if "WASAPI" in api["name"]:
            index = api[f"default_{kind}_device"]
            if index >= 0:
                return index, sd.WasapiSettings(auto_convert=True)
    return None, None            # fall back to PortAudio's default device


class Microphone:
    """16 kHz mono frames of 512 samples with their capture time."""

    def __init__(self, device: int | None = None) -> None:
        self.device = device
        self._queue: queue.Queue = queue.Queue(maxsize=2000)
        self._stream = None

    def start(self) -> None:
        _init_com()
        import sounddevice as sd

        device, settings = _device("input", self.device)

        def callback(data, frames, info, status) -> None:
            try:
                self._queue.put_nowait((data[:, 0].copy(), time.perf_counter()))
            except queue.Full:
                pass

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=FRAME,
                                      device=device, extra_settings=settings, callback=callback)
        self._stream.start()

    def read(self, timeout: float = 0.5) -> tuple[np.ndarray, float] | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def active(self) -> bool:
        return self._stream is not None and self._stream.active

    def flush(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


SLICE_S = 0.02                # how often playback looks whether it should stop


def _slices(chunk: np.ndarray, sample_rate: int):
    step = max(1, int(sample_rate * SLICE_S))
    for i in range(0, len(chunk), step):
        yield chunk[i:i + step]


class Speaker:
    """Plays float32 chunks; opened per reply so a new default device is picked up.

    on_played(samples, sample_rate) receives everything sent to the device (the echo canceller's reference).
    """

    def __init__(self, sample_rate: int, device: int | None = None,
                 on_played: Callable[[np.ndarray, int], None] | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self.on_played = on_played
        self._stream = None

    def prepare(self) -> None:
        """Open the device ahead of the first chunk (opening takes a couple of hundred ms)."""
        _init_com()
        import sounddevice as sd

        if self._stream is None:
            device, settings = _device("output", self.device)
            self._stream = sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32", device=device,
                                           extra_settings=settings, latency="low")
            self._stream.start()

    def play(self, chunk: np.ndarray, stop: threading.Event | None = None) -> float:
        """Blocks while the device buffer is full. Returns when the chunk starts to be heard."""
        self.prepare()
        heard = time.perf_counter() + self._stream.latency
        for piece in _slices(np.asarray(chunk, dtype=np.float32).reshape(-1), self.sample_rate):
            if stop is not None and stop.is_set():
                break
            if self.on_played:
                self.on_played(piece, self.sample_rate)
            self._stream.write(piece.reshape(-1, 1))
        return heard

    def abort(self) -> None:
        """Stop now, throwing away what is buffered. Call from the thread that plays."""
        if self._stream is not None:
            stream, self._stream = self._stream, None
            stream.abort()
            stream.close()

    def finish(self) -> None:
        """Wait until everything has been played, then release the device."""
        if self._stream is not None:
            stream, self._stream = self._stream, None
            stream.stop()                 # blocks until the buffered audio has played
            stream.close()


class FileSpeaker:
    """Stands in for the speaker: collects each reply and optionally writes it to a wav file."""

    def __init__(self, sample_rate: int, folder: Path | None = None) -> None:
        self.sample_rate = sample_rate
        self.folder = folder
        self.replies: list[np.ndarray] = []
        self._chunks: list[np.ndarray] = []

    def prepare(self) -> None:
        pass

    def play(self, chunk: np.ndarray, stop: threading.Event | None = None) -> float:
        self._chunks.append(np.array(chunk, dtype=np.float32))
        return time.perf_counter()

    def abort(self) -> None:
        self.finish()                             # keep what had been "played" until the interruption

    def finish(self) -> None:
        if not self._chunks:
            return
        audio, self._chunks = np.concatenate(self._chunks), []
        self.replies.append(audio)
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)
            sf.write(self.folder / f"reply_{len(self.replies):02d}.wav", audio, self.sample_rate)


class PacedSpeaker(FileSpeaker):
    """A FileSpeaker that takes as long as real playback would, so interruptions can be measured silently."""

    def __init__(self, sample_rate: int, folder: Path | None = None,
                 on_played: Callable[[np.ndarray, int], None] | None = None) -> None:
        super().__init__(sample_rate, folder)
        self.on_played = on_played
        self.stopped_at: float | None = None      # when playback was last cut off

    def play(self, chunk: np.ndarray, stop: threading.Event | None = None) -> float:
        heard = time.perf_counter()
        for piece in _slices(np.asarray(chunk, dtype=np.float32).reshape(-1), self.sample_rate):
            if stop is not None and stop.is_set():
                break
            self._chunks.append(np.array(piece))
            if self.on_played:
                self.on_played(piece, self.sample_rate)
            time.sleep(len(piece) / self.sample_rate)
        return heard

    def abort(self) -> None:
        self.stopped_at = time.perf_counter()
        self.finish()

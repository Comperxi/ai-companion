"""GPU memory readings.

On Windows (WDDM) per-process VRAM is usually unavailable, so we measure the
device-wide "used" value and attribute deltas around model loads.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time


class GpuMonitor:
    def __init__(self, index: int = 0):
        self.index = index
        self._nvml = None
        try:
            import pynvml  # provided by nvidia-ml-py

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            self._nvml = None

    @property
    def available(self) -> bool:
        return self._nvml is not None or shutil.which("nvidia-smi") is not None

    def name(self) -> str:
        if self._nvml:
            n = self._nvml.nvmlDeviceGetName(self._handle)
            return n.decode() if isinstance(n, bytes) else n
        return self._smi("name") or "unknown"

    def used_mb(self) -> float | None:
        if self._nvml:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20
        v = self._smi("memory.used")
        return float(v) if v else None

    def total_mb(self) -> float | None:
        if self._nvml:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).total / 2**20
        v = self._smi("memory.total")
        return float(v) if v else None

    def settle(self, tol_mb: float = 30.0, stable: int = 4, interval: float = 0.5, timeout: float = 20.0) -> float | None:
        """Wait until used VRAM stops changing (a just-stopped server frees memory late) and return it."""
        last, n, t0 = None, 0, time.time()
        while time.time() - t0 < timeout:
            v = self.used_mb()
            if v is None:
                return None
            n = n + 1 if last is not None and abs(v - last) <= tol_mb else 0
            last = v
            if n >= stable:
                break
            time.sleep(interval)
        return last

    def start_peak(self, interval: float = 0.1) -> None:
        """Sample device-wide used VRAM in the background until stop_peak()."""
        self._peak = self.used_mb() or 0.0
        self._stop = threading.Event()

        def loop() -> None:
            while not self._stop.is_set():
                v = self.used_mb()
                if v and v > self._peak:
                    self._peak = v
                self._stop.wait(interval)

        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def stop_peak(self) -> float | None:
        self._stop.set()
        self._th.join()
        return self._peak or None

    def shared_mb(self) -> float | None:
        """Windows shared GPU memory in use (system RAM used as VRAM). Large values mean VRAM spilled."""
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 r"(Get-Counter '\GPU Adapter Memory(*)\Shared Usage').CounterSamples | "
                 "Measure-Object CookedValue -Maximum | % Maximum"],
                capture_output=True, text=True, timeout=20).stdout.strip()
            return float(out) / 2**20 if out else None
        except Exception:
            return None

    def _smi(self, field: str) -> str | None:
        if not shutil.which("nvidia-smi"):
            return None
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits", f"-i={self.index}"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            return out or None
        except Exception:
            return None

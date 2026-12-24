"""Start/stop helper processes (llama-server, ASR worker, TTS worker)."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, Sequence

import httpx


class ProcessStartError(RuntimeError):
    pass


def wait_http_ok(url: str, timeout_s: float, proc: subprocess.Popen | None = None,
                 log_path: Path | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = _tail(log_path)
            raise ProcessStartError(f"process exited with code {proc.returncode} before becoming ready.\n{tail}")
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
            last_err = f"HTTP {r.status_code}"
        except httpx.HTTPError as e:
            last_err = type(e).__name__
        time.sleep(0.5)
    raise ProcessStartError(f"timeout waiting for {url} ({last_err}).\n{_tail(log_path)}")


def _tail(path: Path | None, n: int = 40) -> str:
    if not path or not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "--- log tail ---\n" + "\n".join(lines[-n:])


@contextlib.contextmanager
def managed_process(cmd: Sequence[str], *, health_url: str, log_path: Path,
                    cwd: Path | None = None, env: dict | None = None,
                    startup_timeout_s: float = 600.0) -> Iterator[subprocess.Popen]:
    """Run cmd, wait for health_url to return 200, kill on exit.

    stdout/stderr go to log_path (model loading can be very chatty)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, **(env or {})}
    full_env.setdefault("PYTHONUNBUFFERED", "1")
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    if _http_ok(health_url):
        # Something (often a leaked worker from an earlier run) already answers here. The new
        # process would fail to bind, and the health check would pass against the old one.
        raise ProcessStartError(f"{health_url} is already served by another process; stop it first.")
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=full_env, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=creationflags)
        try:
            wait_http_ok(health_url, startup_timeout_s, proc, log_path)
            yield proc
        finally:
            _terminate(proc)


def _http_ok(url: str) -> bool:
    try:
        return httpx.get(url, timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        # `uv run` / uvicorn.exe are launchers: terminating them leaves the real Python
        # worker (and its VRAM) alive, so kill the whole process tree.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc.wait(timeout=15)
            return
        except subprocess.TimeoutExpired:
            pass
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)

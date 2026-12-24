"""Start the ASR and TTS workers (separate virtual environments, called over local HTTP).

`cfg` is the content of config/phase0.yaml (sections asr and tts).
"""
from __future__ import annotations

import contextlib
import shutil
from pathlib import Path
from typing import Iterator

from .config import ROOT
from .procs import managed_process

LOG_DIR = ROOT / "results" / "logs"


def _uv() -> str:
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not found on PATH (run scripts/setup.ps1)")
    return uv


@contextlib.contextmanager
def asr_worker(cfg: dict, log_dir: Path = LOG_DIR) -> Iterator[str]:
    a = cfg["asr"]
    port = a["port"]
    projects = {"sense": "workers/asr_sense", "whisper": "workers/asr_whisper", "qwen": "workers/asr"}
    proj = projects[a.get("engine", "qwen")]
    cmd = [_uv(), "run", "--project", proj, "uvicorn", "server:app",
           "--app-dir", proj, "--host", "127.0.0.1", "--port", port]
    env = {"ASR_MODEL": a["model"], "ASR_DEVICE": a.get("device", "cuda:0")}
    for k, v in (a.get("env") or {}).items():
        env[str(k)] = str(v)
    with managed_process(cmd, health_url=f"http://127.0.0.1:{port}/health",
                         log_path=log_dir / "asr_worker.log", cwd=ROOT, env=env):
        yield f"http://127.0.0.1:{port}"


def tts_variant(cfg: dict, name: str) -> dict:
    for v in cfg["tts"]["variants"]:
        if v["name"] == name:
            return v
    raise KeyError(f"unknown tts variant {name}")


@contextlib.contextmanager
def tts_worker(cfg: dict, variant: dict, log_dir: Path = LOG_DIR) -> Iterator[str]:
    t = cfg["tts"]
    port = t["port"]
    if not (ROOT / t["ref_audio"]).exists():
        raise FileNotFoundError(
            f"{t['ref_audio']} missing: run `uv run --project workers/tts python scripts/voice/make_voice_ref.py`")
    cmd = [_uv(), "run", "--project", "workers/tts", "uvicorn", "server:app",
           "--app-dir", "workers/tts", "--host", "127.0.0.1", "--port", port]
    env = {"TTS_MODEL": variant["model"], "TTS_BACKEND": variant.get("backend", "torch"),
           "TTS_REF_AUDIO": str(ROOT / t["ref_audio"]), "TTS_REF_TEXT": str(ROOT / t["ref_text"]),
           # English references made from a voice; the worker uses the one that belongs to this voice, if any
           "TTS_EN_REFS": str(ROOT / t["en_refs"]) if t.get("en_refs") else "",
           "TTS_JA_REFS": str(ROOT / t["ja_refs"]) if t.get("ja_refs") else "",
           "TTS_ZH_REFS": str(ROOT / t["zh_refs"]) if t.get("zh_refs") else ""}
    with managed_process(cmd, health_url=f"http://127.0.0.1:{port}/health",
                         log_path=log_dir / f"tts_worker_{variant['name']}.log", cwd=ROOT, env=env):
        yield f"http://127.0.0.1:{port}"

"""Shared local server lifecycle and API target construction."""
from __future__ import annotations

import contextlib
import glob
from pathlib import Path
from typing import Iterator

from companion.procs import managed_process

from .client import LLMTarget
from .targets import api_target, missing_api_key

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "results" / "logs"


def resolve_glob(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(ROOT / pattern)))
    return Path(hits[0]) if hits else None


@contextlib.contextmanager
def llama_server(cfg: dict, cand: dict) -> Iterator[str]:
    llm = cfg["llm"]
    model = resolve_glob(cand["model_glob"])
    if model is None:
        raise FileNotFoundError(f"モデルが見つかりません: {cand['model_glob']}")
    exe = ROOT / llm["server_exe"]
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not found (run scripts/setup.ps1)")
    port = llm["port"]
    kv = llm.get("kv_cache_type", "f16")
    cmd = [
        exe, "-m", model, "--port", port, "--host", "127.0.0.1",
        "-c", llm["ctx"], "-ngl", cand.get("ngl", 99), "--jinja",
        "--flash-attn", "on", "--cache-type-k", kv, "--cache-type-v", kv,
        "--parallel", "1",
        *llm.get("extra_args", []), *cand.get("extra_args", []),
    ]
    with managed_process(cmd, health_url=f"http://127.0.0.1:{port}/health",
                         log_path=LOGS / f"llama-server_{cand['name']}.log", cwd=ROOT,
                         startup_timeout_s=300):
        yield f"http://127.0.0.1:{port}"


def llm_available(cand: dict) -> str | None:
    """None if the candidate can run here, else the reason it cannot (missing model file / API key)."""
    if cand.get("backend") == "openai":
        return missing_api_key(cand)
    return None if resolve_glob(cand["model_glob"]) else f"model file not found ({cand['model_glob']})"


@contextlib.contextmanager
def llm_endpoint(cfg: dict, cand: dict) -> Iterator[LLMTarget]:
    """Local candidates start llama-server; API candidates (backend: openai) just return a target."""
    if cand.get("backend") == "openai":
        reason = llm_available(cand)
        if reason:
            raise RuntimeError(f"{cand['name']}: {reason}")
        yield api_target(cand)
        return
    with llama_server(cfg, cand) as url:
        yield LLMTarget(url=url)

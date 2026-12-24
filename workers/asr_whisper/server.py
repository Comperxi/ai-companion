"""ASR worker: faster-whisper (CTranslate2) on CPU, same API as workers/asr.

Run:  uv run --project workers/asr_whisper uvicorn server:app --app-dir workers/asr_whisper --port 8101

POST /transcribe   body = WAV bytes (any rate, mono or stereo)
                   query: language (optional, e.g. "Japanese"; default auto among ja/en/zh)
                   -> {"text", "language", "elapsed_ms", "audio_ms"}
GET  /health       200 when the model is loaded and warmed up

Env: ASR_MODEL (small / medium / large-v3-turbo ...), ASR_COMPUTE (int8), ASR_THREADS (0 = auto),
     ASR_DEVICE (cpu | cuda), ASR_BEAM (1)
     ASR_PROMPTS      optional JSON {"ja": "...", ...}: text the transcript is styled after (e.g. to keep fillers)
     ASR_TOKENS_PER_S optional cap on the transcript length, so that a repetition loop ends early
"""
from __future__ import annotations

import io
import json
import os
import time

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request


def _add_cuda_dlls() -> None:
    """Make the pip-installed cuBLAS / cuDNN DLLs visible to CTranslate2 on Windows."""
    if os.name != "nt":
        return
    import importlib.util
    from pathlib import Path

    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(pkg)
        for loc in (spec.submodule_search_locations or []) if spec else []:
            b = Path(loc) / "bin"
            if b.is_dir():
                os.add_dll_directory(str(b))
                os.environ["PATH"] = f"{b}{os.pathsep}{os.environ['PATH']}"


_add_cuda_dlls()
from faster_whisper import WhisperModel  # noqa: E402

MODEL_ID = os.environ.get("ASR_MODEL", "small")
DEVICE = os.environ.get("ASR_DEVICE", "cpu")
COMPUTE = os.environ.get("ASR_COMPUTE", "int8")
THREADS = int(os.environ.get("ASR_THREADS", "0"))
BEAM = int(os.environ.get("ASR_BEAM", "1"))
PROMPTS: dict[str, str] = json.loads(os.environ.get("ASR_PROMPTS", "{}"))
TOKENS_PER_S = float(os.environ.get("ASR_TOKENS_PER_S", "0"))

CODE_TO_NAME = {"ja": "Japanese", "en": "English", "zh": "Chinese"}
NAME_TO_CODE = {v.lower(): k for k, v in CODE_TO_NAME.items()}

app = FastAPI()
_model: WhisperModel | None = None


def _resample(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio
    n = int(round(len(audio) * 16000 / sr))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def _run(audio: np.ndarray, language: str | None) -> tuple[str, str]:
    assert _model is not None
    code = NAME_TO_CODE.get((language or "").lower()) if language else None
    if code is None:  # restrict auto-detection to the three supported languages
        _, _, probs = _model.detect_language(audio)
        code = max(CODE_TO_NAME, key=lambda c: dict(probs).get(c, 0.0))
    cap = int(12 + len(audio) / 16000 * TOKENS_PER_S) if TOKENS_PER_S else None
    segs, _ = _model.transcribe(audio, language=code, initial_prompt=PROMPTS.get(code), max_new_tokens=cap, beam_size=BEAM, vad_filter=False,
                                condition_on_previous_text=False, temperature=0.0,
                                without_timestamps=True)
    text = "".join(s.text for s in segs).strip()
    return text, CODE_TO_NAME[code]


@app.on_event("startup")
def _load() -> None:
    global _model
    _model = WhisperModel(MODEL_ID, device=DEVICE, compute_type=COMPUTE, cpu_threads=THREADS)
    warm = (np.random.default_rng(0).standard_normal(16000) * 1e-3).astype(np.float32)
    _run(warm, None)


@app.get("/health")
def health() -> dict:
    if _model is None:
        raise HTTPException(503, "loading")
    return {"ok": True, "model": MODEL_ID, "device": DEVICE, "compute": COMPUTE}


@app.post("/transcribe")
async def transcribe(request: Request, language: str | None = None) -> dict:
    if _model is None:
        raise HTTPException(503, "loading")
    data = await request.body()
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = _resample(audio, int(sr))
    t0 = time.perf_counter()
    text, lang = _run(audio, language)
    return {"text": text, "language": lang,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "audio_ms": round(len(audio) / 16000 * 1000, 1)}

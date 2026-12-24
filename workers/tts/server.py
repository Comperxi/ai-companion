"""TTS worker: Qwen3-TTS (via faster-qwen3-tts) behind a tiny HTTP API.

Run:  uv run --project workers/tts uvicorn server:app --app-dir workers/tts --port 8102

Env:
  TTS_MODEL      HF id, default Qwen/Qwen3-TTS-12Hz-1.7B-Base
  TTS_BACKEND    "torch" (CUDA graphs, default) or "ggml"
  TTS_REF_AUDIO  reference voice wav (made by scripts/voice/make_voice_ref.py)
  TTS_REF_TEXT   transcript of the reference wav (text or path to .txt)
  TTS_EN_REFS    folder of English references made from voices (references.py); empty: none
  TTS_JA_REFS    the same for Japanese (e.g. a Chinese voice reading Japanese without the accent)
  TTS_ZH_REFS    the same for Chinese

POST /synthesize        JSON {text, language, chunk_size?, stream?=true, reply?}
                        -> raw little-endian float32 mono PCM, streamed
                        Phrases streamed with the same reply id continue from the voice of the first (carry.py).
GET  /health            -> {"sample_rate", ...} once loaded + warmed up
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from faster_qwen3_tts import FasterQwen3TTS
from pydantic import BaseModel

import carry
import qwen_tts_fix
import references
from limits import max_new_tokens
from relay import Relay

qwen_tts_fix.apply()

MODEL_ID = os.environ.get("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
BACKEND = os.environ.get("TTS_BACKEND", "torch")
REF_AUDIO = os.environ.get("TTS_REF_AUDIO", "assets/voice/voice_ref.wav")
REF_TEXT = os.environ.get("TTS_REF_TEXT", "assets/voice/voice_ref.txt")
EN_REFS = os.environ.get("TTS_EN_REFS", "")
JA_REFS = os.environ.get("TTS_JA_REFS", "")
ZH_REFS = os.environ.get("TTS_ZH_REFS", "")

LANG = {"ja": "Japanese", "en": "English", "zh": "Chinese"}

app = FastAPI()
_model = None
_sr: int | None = None
_references: dict = {}
_lock = threading.Lock()  # one synthesis at a time on the GPU


class SynthReq(BaseModel):
    text: str
    language: str = "ja"
    chunk_size: int = 4
    stream: bool = True
    reply: str | None = None        # the same for all phrases of one reply


def _to_np(chunk) -> np.ndarray:
    if hasattr(chunk, "detach"):
        chunk = chunk.detach().float().cpu().numpy()
    return np.asarray(chunk, dtype=np.float32).reshape(-1)


def _voice_prompt(audio: np.ndarray, sample_rate: int, text: str):
    """The model's description of a voice, from audio of it and the words spoken."""
    items = _model.model.create_voice_clone_prompt(ref_audio=(audio, sample_rate), ref_text=text)
    return _model.model._prompt_items_to_voice_clone_prompt(items)


_carried = carry.CarriedVoice(_voice_prompt)


@app.on_event("startup")
def _load() -> None:
    global _model, _sr, _references
    if not Path(REF_AUDIO).is_file():
        raise RuntimeError(f"reference voice not found: {REF_AUDIO} (run scripts/voice/make_voice_ref.py first)")
    _references = references.load(REF_AUDIO, REF_TEXT, EN_REFS, JA_REFS, ZH_REFS)
    kwargs = {"backend": "ggml"} if BACKEND == "ggml" else {}
    _model = FasterQwen3TTS.from_pretrained(MODEL_ID, **kwargs)
    _model.warmup(prefill_len=100)
    # one real synthesis per reference: compiles every code path, and prepares each reference voice
    # so that the first reply in a language does not wait for it
    for text, language in [("こんにちは、準備ができました。", "Japanese"), ("Hello, I am ready.", "English"),
                           ("你好，我准备好了。", "Chinese")]:
        if language != "Japanese" and language not in _references:
            continue
        for _chunk, sr, _timing in _model.generate_voice_clone_streaming(
            text=text, language=language, chunk_size=4, **references.for_language(_references, language),
        ):
            _sr = int(sr)


@app.get("/health")
def health() -> dict:
    if _model is None or _sr is None:
        raise HTTPException(503, "loading")
    return {"ok": True, "model": MODEL_ID, "backend": BACKEND, "sample_rate": _sr,
            "english_reference": "English" in _references,
            "own_references": sorted(k for k in _references if k)}


@app.post("/synthesize")
def synthesize(req: SynthReq):
    if _model is None:
        raise HTTPException(503, "loading")
    lang = LANG.get(req.language, req.language)

    voice = references.for_language(_references, lang)
    reply = req.reply if BACKEND == "torch" else None     # the ggml backend takes no prepared voice

    def gen():
        t0 = time.perf_counter()
        if req.stream:
            cap = max_new_tokens(req.text, lang)
            carried = _carried.reference(reply, lang)
            said: list[np.ndarray] = []
            for chunk, sr, _timing in _model.generate_voice_clone_streaming(
                text=req.text, language=lang, **(carried or voice),
                chunk_size=req.chunk_size, max_new_tokens=cap,
            ):
                audio = _to_np(chunk)
                if reply and not carried:
                    said.append(audio)
                yield audio.tobytes()
            if said:        # reached only when the phrase was synthesised to its end, not when interrupted
                _carried.keep(reply, lang, req.text, np.concatenate(said), int(sr), cap)
        else:
            audio_list, _sr2 = _model.generate_voice_clone(
                text=req.text, language=lang, **voice,
                max_new_tokens=max_new_tokens(req.text, lang),
            )
            yield _to_np(audio_list[0]).tobytes()
        carried_note = " (carried voice)" if req.stream and carried else ""
        print(f"[tts] {len(req.text)} chars in {time.perf_counter() - t0:.2f}s{carried_note}", flush=True)

    return _Synthesis(Relay(gen, _lock), media_type="application/octet-stream",
                      headers={"X-Sample-Rate": str(_sr)})


class _Synthesis(StreamingResponse):
    """Stops the synthesis however the response ends, including the client hanging up."""

    def __init__(self, relay: Relay, **kwargs) -> None:
        super().__init__(relay, **kwargs)
        self.relay = relay

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.relay.stop()

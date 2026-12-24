"""Local CPU transcription, with a lazy second opinion for Japanese."""
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
import sherpa_onnx as so
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request

from checks import candidates, decide, needs_review
from models import ROOT, SENSE, REAZON, PARTS

NAMES = {"ja": "Japanese", "en": "English", "zh": "Chinese"}
THREADS = int(os.getenv("ASR_THREADS", "4"))


class Recognizer:
    def __init__(self):
        self.dictionary = json.loads((ROOT / "config/stt_dictionary.json").read_text(encoding="utf-8"))
        self.primary = so.OfflineRecognizer.from_sense_voice(
            str(SENSE / "model.int8.onnx"), str(SENSE / "tokens.txt"), num_threads=THREADS)
        self.secondary = None

    @staticmethod
    def decode(model, audio):
        stream = model.create_stream()
        stream.accept_waveform(16000, audio)
        model.decode_stream(stream)
        return stream.result.text.strip(), stream.result.lang.strip("<|>")

    def review(self, audio):
        if self.secondary is None:
            self.secondary = so.OfflineRecognizer.from_transducer(
                *(str(REAZON / file) for file in PARTS), tokens=str(REAZON / "tokens.txt"), num_threads=THREADS)
        return self.decode(self.secondary, audio)[0]

    def run(self, audio, language):
        forced = next((k for k, v in NAMES.items() if language in (k, v)), None)
        if forced:
            # Explicit retry only. Do not keep an extra model resident.
            recognizer = so.OfflineRecognizer.from_sense_voice(
                str(SENSE / "model.int8.onnx"), str(SENSE / "tokens.txt"),
                num_threads=THREADS, language=forced)
            text, _ = self.decode(recognizer, audio)
            code = forced
        else:
            text, code = self.decode(self.primary, audio)
        raw, question, retry = text, "", False
        if code == "ja" and text:
            options = candidates(text, self.dictionary)
            if needs_review(text, options):
                retry = True
                try:
                    other = self.review(audio)
                except Exception:
                    logging.exception("ReazonSpeech unavailable")
                    other = ""
                text, question = decide(text, other, options)
        return {"text": text, "language": NAMES.get(code, code), "raw": raw,
                "reviewed": retry, "clarification": question}


@asynccontextmanager
async def lifespan(app):
    app.state.recognizer = Recognizer()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True, "model": "SenseVoice-Small", "compute": "int8", "device": "cpu",
            "secondary_loaded": app.state.recognizer.secondary is not None}


@app.post("/transcribe")
async def transcribe(request: Request, language: str | None = None):
    try:
        audio, rate = sf.read(io.BytesIO(await request.body()), dtype="float32", always_2d=True)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, "Invalid audio") from exc
    if not len(audio):
        raise HTTPException(400, "Empty audio")
    audio = audio.mean(axis=1)
    if rate != 16000:
        n = max(1, round(len(audio) * 16000 / rate))
        audio = np.interp(np.linspace(0, len(audio)-1, n), np.arange(len(audio)), audio).astype("float32")
    started = time.perf_counter()
    result = app.state.recognizer.run(audio, language)
    return dict(result, elapsed_ms=round((time.perf_counter()-started)*1000, 1), audio_ms=len(audio)/16)

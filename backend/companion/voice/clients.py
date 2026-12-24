"""HTTP clients for the ASR and TTS workers."""
from __future__ import annotations

import io
from typing import Iterator

import httpx
import numpy as np
import soundfile as sf

from .vad import SAMPLE_RATE

_NAMES = {"ja": "Japanese", "en": "English", "zh": "Chinese"}
_CODES = {v.lower(): k for k, v in _NAMES.items()}


class AsrClient:
    def __init__(self, url: str, client: httpx.Client | None = None) -> None:
        self.url = url
        self.client = client or httpx.Client(timeout=60)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> tuple[str, str]:
        """16 kHz mono float audio -> (text, language code)."""
        text, lang, _ = self.transcribe_checked(audio, language)
        return text, lang

    def transcribe_checked(self, audio: np.ndarray, language: str | None = None) -> tuple[str, str, str]:
        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="FLOAT")
        params = {"language": _NAMES[language]} if language in _NAMES else {}
        r = self.client.post(f"{self.url}/transcribe", params=params, content=buf.getvalue())
        r.raise_for_status()
        data = r.json()
        lang = str(data.get("language", "")).lower()
        return str(data.get("text", "")).strip(), _CODES.get(lang, lang), data.get("clarification", "")


class TtsClient:
    def __init__(self, url: str, client: httpx.Client | None = None) -> None:
        self.url = url
        self.client = client or httpx.Client(timeout=120)
        r = self.client.get(f"{url}/health")
        r.raise_for_status()
        self.sample_rate = int(r.json()["sample_rate"])

    def stream(self, text: str, language: str, chunk_size: int = 2,
               reply: str | None = None) -> Iterator[np.ndarray]:
        """Audio chunks (float32 mono at sample_rate) as the worker produces them. Phrases given the same
        reply id continue from the voice of the first of them."""
        body = {"text": text, "language": language, "chunk_size": chunk_size, "stream": True}
        if reply:
            body["reply"] = reply
        rest = b""
        with self.client.stream("POST", f"{self.url}/synthesize", json=body) as r:
            r.raise_for_status()
            for data in r.iter_bytes():
                data = rest + data
                n = len(data) // 4 * 4
                rest = data[n:]
                if n:
                    yield np.frombuffer(data[:n], dtype="<f4")

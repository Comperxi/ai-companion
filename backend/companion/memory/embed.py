"""Text embeddings for memory search (multilingual-e5-small on the CPU)."""
from __future__ import annotations

import threading
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...
    def encode_query(self, text: str) -> np.ndarray: ...


class E5Embedder:
    """Loads on first use (a few seconds); warm_up() does it in the background."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self._encoding = threading.Lock()      # the app and Discord may ask at the same time

    @property
    def ready(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                from transformers.utils import logging as hf_logging

                hf_logging.disable_progress_bar()      # loading happens behind the chat prompt
                try:  # already downloaded: do not touch the network
                    self._model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
                except OSError:
                    self._model = SentenceTransformer(self.model_name, device="cpu")
            return self._model

    def warm_up(self) -> None:
        def load() -> None:
            try:
                self.encode_query("warm up")
            except Exception:  # reported by the first real call instead
                pass

        threading.Thread(target=load, daemon=True).start()

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        with self._encoding:
            return np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                              dtype=np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])    # prefixes required by the e5 models

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([f"query: {text}"])[0]

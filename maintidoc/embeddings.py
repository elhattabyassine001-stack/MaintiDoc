"""Lazy-loaded embedding models: BGE-M3 for text, CLIP for figures and photos."""

from __future__ import annotations

import io
import os
import threading

import numpy as np
from PIL import Image

from .config import Settings


class Encoders:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._text = None
        self._clip = None
        self._lock = threading.Lock()

    def _load(self, name: str):
        from sentence_transformers import SentenceTransformer

        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            return SentenceTransformer(name, device=self.settings.embedding_device, local_files_only=True)
        except Exception:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            return SentenceTransformer(name, device=self.settings.embedding_device)
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    def warm_up(self) -> None:
        """Pre-load BGE-M3 and CLIP into memory so the first chat turn avoids cold-import latency."""
        _ = self.text_model
        _ = self.clip_model

    @property
    def text_model(self):
        with self._lock:
            if self._text is None:
                self._text = self._load(self.settings.text_model)
        return self._text

    @property
    def clip_model(self):
        with self._lock:
            if self._clip is None:
                self._clip = self._load(self.settings.visual_model)
        return self._clip

    def encode_text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.settings.text_dimension), dtype=np.float32)
        vectors = self.text_model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=8)
        return np.asarray(vectors, dtype=np.float32)

    def encode_clip_text(self, texts: list[str]) -> np.ndarray:
        vectors = self.clip_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def encode_images(self, images: list[bytes]) -> np.ndarray:
        if not images:
            return np.empty((0, self.settings.visual_dimension), dtype=np.float32)
        pil = [Image.open(io.BytesIO(data)).convert("RGB") for data in images]
        vectors = self.clip_model.encode(pil, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

"""Local speech-to-text transcription using faster-whisper on CPU."""

from __future__ import annotations

import io
import os
import threading
from typing import Any

import httpx
import numpy as np

from .config import Settings

MAX_AUDIO_BYTES = 25 * 1024 * 1024
TARGET_SAMPLE_RATE = 16000
DEFAULT_ALLOWED_LANGUAGES: tuple[str, ...] = ("fr", "en")

DOMAIN_PROMPT = (
    "Maintenance SAN, Dell PowerVault ME5, ME5012, ME5024, ME5084, PSU, PCM, FCM, DDIC, OPS, "
    "LED, voyant, iSCSI, Fibre Channel, MPIO, événement 551, AL-01, DIAG-FC-01, DISC-02, PROC-SAN-01, ticket GLPI."
)


class SpeechError(ValueError):
    """Raised when uploaded audio is empty, oversized, undecodable, or contains no speech."""


def _decode_audio_16k_mono(audio_bytes: bytes) -> np.ndarray:
    """Decode WAV/OGG/Opus/MP3/M4A/WebM bytes in memory to 16 kHz mono float32 samples."""
    import av

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(audio_bytes), mode="r") as container:
        if not container.streams.audio:
            raise SpeechError("Aucune piste audio trouvée dans le fichier.")
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray()[0])
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray()[0])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


class SpeechTranscriber:
    """Lazy-loaded CPU Whisper transcriber supporting WAV, OGG/Opus, MP3, M4A, and WebM."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        from faster_whisper import WhisperModel

        try:
            return WhisperModel(
                self.settings.whisper_model,
                device=self.settings.whisper_device,
                compute_type=self.settings.whisper_compute_type,
                local_files_only=True,
            )
        except Exception:
            return WhisperModel(
                self.settings.whisper_model,
                device=self.settings.whisper_device,
                compute_type=self.settings.whisper_compute_type,
                local_files_only=False,
            )

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                self._model = self._load()
        return self._model

    def warm_up(self) -> None:
        """Pre-load Whisper model weights into memory."""
        _ = self.model

    def _resolve_language(self, audio_arr: np.ndarray, explicit_lang: str | None) -> str:
        """Constrain auto-detection to configured languages (default: fr, en) to avoid short-clip drift."""
        if explicit_lang:
            return explicit_lang
        raw_allowed = os.getenv("MAINTIDOC_WHISPER_LANGUAGES", ",".join(DEFAULT_ALLOWED_LANGUAGES))
        allowed = [c.strip().lower() for c in raw_allowed.split(",") if c.strip()] or list(DEFAULT_ALLOWED_LANGUAGES)
        if len(allowed) == 1:
            return allowed[0]
        try:
            _detected, _prob, all_probs = self.model.detect_language(audio=audio_arr)
            prob_map = {str(code).lower(): float(prob) for code, prob in (all_probs or ())}
            if prob_map:
                return max(allowed, key=lambda code: prob_map.get(code, 0.0))
        except Exception:
            pass
        return allowed[0]

    def _transcribe_groq(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, Any] | None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            return None
        if audio_bytes[:4] == b"RIFF":
            filename, mime = "voice.wav", "audio/wav"
        elif audio_bytes[:4] == b"\x1a\x45\xdf\xa3":
            filename, mime = "voice.webm", "audio/webm"
        elif audio_bytes[:4] == b"fLaC":
            filename, mime = "voice.flac", "audio/flac"
        elif audio_bytes[:3] == b"ID3" or audio_bytes[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
            filename, mime = "voice.mp3", "audio/mpeg"
        else:
            filename, mime = "voice.ogg", "audio/ogg"
        data: dict[str, str] = {
            "model": "whisper-large-v3-turbo",
            "prompt": DOMAIN_PROMPT,
            "response_format": "verbose_json",
        }
        if language:
            data["language"] = language
        try:
            resp = httpx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": (filename, audio_bytes, mime)},
                data=data,
                timeout=20.0,
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
            text = str(payload.get("text") or "").strip()
            if not text:
                return None
            return {
                "text": text,
                "language": payload.get("language") or language or "fr",
                "duration_s": round(float(payload.get("duration") or 0.0), 2),
            }
        except Exception:
            return None

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, Any]:
        """Transcribe an audio buffer into text and metadata."""
        if not audio_bytes:
            raise SpeechError("Fichier audio vide.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise SpeechError("Fichier audio trop volumineux (max 25 Mo).")

        explicit_lang = (language or "").strip().lower() or None
        cloud_res = self._transcribe_groq(audio_bytes, language=explicit_lang)
        if cloud_res is not None:
            return cloud_res

        try:
            audio_arr = _decode_audio_16k_mono(audio_bytes)
        except SpeechError:
            raise
        except Exception as exc:
            raise SpeechError(f"Impossible de décoder le message vocal : {exc}") from exc

        if audio_arr.size == 0:
            raise SpeechError("Aucune parole détectée dans le message vocal.")

        lang = self._resolve_language(audio_arr, explicit_lang)

        def _run_pass(*, vad_filter: bool) -> tuple[str, Any]:
            segments, info = self.model.transcribe(
                audio_arr,
                vad_filter=vad_filter,
                beam_size=3,
                condition_on_previous_text=False,
                language=lang,
                initial_prompt=DOMAIN_PROMPT,
            )
            text = " ".join(s.text.strip() for s in segments if getattr(s, "text", "").strip()).strip()
            return text, info

        try:
            transcript, info = _run_pass(vad_filter=True)
            if not transcript:
                transcript, info = _run_pass(vad_filter=False)
        except Exception as exc:
            raise SpeechError(f"Échec de transcription vocale : {exc}") from exc

        if not transcript:
            raise SpeechError("Aucune parole détectée dans le message vocal.")

        return {
            "text": transcript,
            "language": lang,
            "duration_s": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
        }

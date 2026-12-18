"""Thin wrapper around the local Ollama server (qwen3.5:latest by default)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import Settings


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model
        self.vision_model = settings.vision_model or settings.llm_model
        self._client = None
        self._last_loaded_model: str | None = None
        self._no_think_models: set[str] = set()

    def _unload_model(self, model_name: str) -> None:
        """Ask Ollama to unload a previously loaded model to free 8 GB GPU VRAM."""
        try:
            self.client.generate(model=model_name, prompt="", keep_alive=0)
        except Exception:  # pragma: no cover - best-effort VRAM cleanup
            pass

    @property
    def client(self):
        if self._client is None:
            from ollama import Client

            self._client = Client(host=self.settings.ollama_host, timeout=self.settings.llm_timeout_s)
        return self._client

    def health(self) -> dict[str, Any]:
        try:
            names = [m.model for m in self.client.list().models]
        except Exception as exc:  # pragma: no cover - depends on the local service
            return {"reachable": False, "model_present": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"reachable": True, "model_present": self.model in names, "error": None, "models": names}

    def set_model(self, model_name: str, *, vision_model: str | None = None) -> None:
        """Hot-swap the active Ollama text model, unloading the previous model to protect 8 GB VRAM."""
        target = model_name.strip()
        if not target:
            raise ValueError("Model name cannot be empty.")
        prev = self.model
        if prev != target:
            self._unload_model(prev)
            if self._last_loaded_model and self._last_loaded_model != target:
                self._unload_model(self._last_loaded_model)
        self.model = target
        if vision_model:
            self.vision_model = vision_model.strip()
        elif "ft" not in target.lower():
            # Multimodal base models (e.g. qwen3.5:latest) handle both text and images directly
            self.vision_model = target
        elif self.vision_model == target:
            # Keep multimodal VLM for photos when switching to text-only fine-tuned GGUF
            self.vision_model = self.settings.vision_model or self.settings.llm_model
        self._last_loaded_model = None

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        images: list[bytes] | None = None,
        num_predict: int = 700,
    ) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "user", "content": user}
        target_model = self.model
        if images:
            message["images"] = list(images)
            target_model = self.vision_model

        dual_model_mode = self.vision_model != self.model
        if dual_model_mode and self._last_loaded_model and self._last_loaded_model != target_model:
            self._unload_model(self._last_loaded_model)
        keep_alive: int | str = 0 if (dual_model_mode and target_model == self.vision_model) else self.settings.llm_keep_alive

        chat_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": "system", "content": system}, message],
            "format": schema,
            "options": {
                "temperature": 0,
                "num_ctx": self.settings.llm_num_ctx,
                "num_predict": num_predict,
            },
            "keep_alive": keep_alive,
        }
        if target_model not in self._no_think_models:
            chat_kwargs["think"] = False

        try:
            try:
                response = self.client.chat(**chat_kwargs)
            except Exception as exc:
                if "does not support thinking" in str(exc).lower() and "think" in chat_kwargs:
                    self._no_think_models.add(target_model)
                    chat_kwargs.pop("think", None)
                    response = self.client.chat(**chat_kwargs)
                else:
                    raise
        except Exception as exc:
            raise LLMError(f"Ollama call failed: {type(exc).__name__}: {exc}") from exc
        if dual_model_mode:
            self._last_loaded_model = None if keep_alive == 0 else target_model
        content = response.message.content or ""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Model returned invalid JSON: {content[:200]}") from exc
        if not isinstance(parsed, dict):
            raise LLMError("Model returned a non-object JSON value.")
        return parsed

    def describe_figure(self, png: bytes, caption: str, cache_dir: Path) -> str:
        """Transcribe and describe a technical figure once; cached by image hash and vision model."""
        key = hashlib.sha256(png + self.vision_model.encode()).hexdigest()[:32]
        cache_file = cache_dir / f"{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))["description"]
        schema = {
            "type": "object",
            "properties": {
                "visible_text": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["visible_text", "description"],
        }
        result = self.chat_json(
            system=(
                "Tu analyses des schémas techniques d'un manuel de maintenance SAN fictif. "
                "Réponds en français, factuellement, sans rien inventer."
            ),
            user=(
                f"Légende du document : {caption or 'aucune'}\n"
                "1) visible_text : transcris tous les textes lisibles de l'image.\n"
                "2) description : décris en 2 à 4 phrases les éléments représentés et leurs relations."
            ),
            schema=schema,
            images=[png],
            num_predict=500,
        )
        text = f"Textes visibles : {result.get('visible_text', '').strip()}\nDescription : {result.get('description', '').strip()}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"model": self.vision_model, "description": text}, ensure_ascii=False), encoding="utf-8")
        return text

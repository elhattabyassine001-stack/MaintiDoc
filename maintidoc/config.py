"""Runtime configuration, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def load_dotenv_file(dotenv_path: Path | None = None) -> int:
    """Load key=value pairs from `.env` into `os.environ` without overwriting non-empty vars."""
    target = dotenv_path or (PROJECT_DIR / ".env")
    if not target.exists():
        return 0
    loaded = 0
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and not os.environ.get(key, "").strip() and value:
            os.environ[key] = value
            loaded += 1
    return loaded


def _default_pdf() -> Path:
    configured = os.getenv("MAINTIDOC_DEFAULT_PDF", "").strip()
    if configured:
        return Path(configured)
    me5 = PROJECT_DIR / "me5-om.pdf"
    return me5 if me5.exists() else PROJECT_DIR / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"


def _default_equipment() -> str:
    return os.getenv("MAINTIDOC_DEFAULT_EQUIPMENT", "").strip()


@dataclass(frozen=True)
class Settings:
    project_dir: Path = PROJECT_DIR
    data_dir: Path = field(default_factory=lambda: Path(_env("MAINTIDOC_DATA_DIR", str(PROJECT_DIR / "data"))))
    bundled_pdf: Path = field(default_factory=_default_pdf)
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    llm_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen3.5:latest"))
    vision_model: str | None = field(default_factory=lambda: os.getenv("MAINTIDOC_VISION_MODEL", "").strip() or None)
    doc_llm_model: str | None = field(default_factory=lambda: os.getenv("MAINTIDOC_DOC_MODEL", "").strip() or None)
    ops_llm_model: str | None = field(default_factory=lambda: os.getenv("MAINTIDOC_OPS_MODEL", "").strip() or None)
    llm_num_ctx: int = field(default_factory=lambda: int(_env("MAINTIDOC_NUM_CTX", "8192")))
    llm_keep_alive: str = field(default_factory=lambda: _env("MAINTIDOC_KEEP_ALIVE", "15m"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("MAINTIDOC_LLM_TIMEOUT", "240")))
    text_model: str = field(default_factory=lambda: _env("MAINTIDOC_TEXT_MODEL", "BAAI/bge-m3"))
    visual_model: str = field(default_factory=lambda: _env("MAINTIDOC_VISUAL_MODEL", "sentence-transformers/clip-ViT-B-32"))
    embedding_device: str = field(default_factory=lambda: _env("MAINTIDOC_EMBED_DEVICE", "cpu"))
    whisper_model: str = field(default_factory=lambda: _env("MAINTIDOC_WHISPER_MODEL", "base"))
    whisper_device: str = field(default_factory=lambda: _env("MAINTIDOC_WHISPER_DEVICE", "cpu"))
    whisper_compute_type: str = field(default_factory=lambda: _env("MAINTIDOC_WHISPER_COMPUTE_TYPE", "int8"))
    qdrant_url: str | None = field(default_factory=lambda: os.getenv("QDRANT_URL", "").strip() or None)
    describe_figures: bool = field(default_factory=lambda: _env("MAINTIDOC_DESCRIBE_FIGURES", "1") != "0")
    default_equipment_id: str = field(default_factory=_default_equipment)

    def __post_init__(self) -> None:
        if not self.default_equipment_id:
            inferred = "ME5024-01" if "me5" in self.bundled_pdf.name.casefold() else "SAN-LAB-2000"
            object.__setattr__(self, "default_equipment_id", inferred)
    jwt_secret: str | None = field(default_factory=lambda: os.getenv("MAINTIDOC_JWT_SECRET", "").strip() or None)
    jwt_ttl_seconds: int = field(default_factory=lambda: int(_env("MAINTIDOC_JWT_TTL", "28800")))
    auto_seed_demo_users: bool = field(default_factory=lambda: _env("MAINTIDOC_AUTO_SEED_DEMO", "1") != "0")
    ticketing_backend: str = field(default_factory=lambda: _env("MAINTIDOC_TICKETING_BACKEND", "local").lower())
    glpi_url: str | None = field(default_factory=lambda: os.getenv("GLPI_URL", "").strip() or None)
    glpi_app_token: str | None = field(default_factory=lambda: os.getenv("GLPI_APP_TOKEN", "").strip() or None)
    glpi_user_token: str | None = field(default_factory=lambda: os.getenv("GLPI_USER_TOKEN", "").strip() or None)
    glpi_verify_ssl: bool = field(default_factory=lambda: _env("GLPI_VERIFY_SSL", "1") != "0")
    glpi_timeout_s: float = field(default_factory=lambda: float(_env("GLPI_TIMEOUT", "15")))
    use_sqlite_checkpointer: bool = field(default_factory=lambda: _env("MAINTIDOC_SQLITE_CHECKPOINTER", "1") != "0")
    log_format: str = field(default_factory=lambda: _env("MAINTIDOC_LOG_FORMAT", "text").lower())
    api_url: str | None = field(default_factory=lambda: os.getenv("MAINTIDOC_API_URL", "").strip() or None)

    text_dimension: int = 1024
    visual_dimension: int = 512

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def qdrant_dir(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def maintenance_db(self) -> Path:
        configured = os.getenv("MAINTIDOC_LOCAL_DB", "").strip()
        return Path(configured) if configured else self.data_dir / "maintenance.sqlite3"

    @property
    def auth_db(self) -> Path:
        configured = os.getenv("MAINTIDOC_AUTH_DB", "").strip()
        return Path(configured) if configured else self.data_dir / "auth.sqlite3"

    @property
    def jwt_secret_file(self) -> Path:
        return self.data_dir / ".jwt_secret"

    @property
    def checkpoints_db(self) -> Path:
        configured = os.getenv("MAINTIDOC_CHECKPOINTS_DB", "").strip()
        return Path(configured) if configured else self.data_dir / "checkpoints.sqlite3"

    @property
    def figure_cache_dir(self) -> Path:
        return self.data_dir / "figure_descriptions"

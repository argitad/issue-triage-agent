"""Configuration loaded from environment variables (and .env if present)."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class ModelProfile:
    """A chat model reachable through an OpenAI-compatible API."""

    name: str
    base_url: str
    api_key: str
    chat_model: str


_PROFILE_DEFAULTS = {
    # Ollama exposes an OpenAI-compatible API at /v1
    "LOCAL": ("http://localhost:11434/v1", "ollama", "qwen2.5:7b"),
}


def get_profile(name: str | None = None) -> ModelProfile:
    """Return the model profile called `name` (e.g. 'local' or 'cloud').

    Each profile reads <NAME>_BASE_URL, <NAME>_API_KEY and <NAME>_CHAT_MODEL.
    """
    name = (name or _env("LLM_PROFILE", "local")).lower()
    prefix = name.upper()
    base_d, key_d, model_d = _PROFILE_DEFAULTS.get(prefix, ("", "", ""))
    base = _env(f"{prefix}_BASE_URL", base_d)
    key = _env(f"{prefix}_API_KEY", key_d)
    model = _env(f"{prefix}_CHAT_MODEL", model_d)
    if not base or not model:
        raise ValueError(
            f"Model profile '{name}' is not configured: set {prefix}_BASE_URL and {prefix}_CHAT_MODEL"
        )
    return ModelProfile(name=name, base_url=base.rstrip("/"), api_key=key, chat_model=model)


DEFAULT_LABELS = "bug,question,documentation,enhancement,duplicate,needs-info"
_FALLBACK_SECRET = secrets.token_hex(32)


@dataclass(frozen=True)
class Settings:
    embed_base_url: str
    embed_api_key: str
    embed_model: str
    data_dir: Path
    github_token: str
    triage_api_key: str
    approval_secret: str
    public_base_url: str
    allowed_labels: tuple[str, ...]
    project_name: str
    top_k: int
    max_agent_steps: int

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def pending_file(self) -> Path:
        return self.data_dir / "pending.json"


def get_settings() -> Settings:
    labels = tuple(
        l.strip().lower() for l in _env("ALLOWED_LABELS", DEFAULT_LABELS).split(",") if l.strip()
    )
    return Settings(
        embed_base_url=_env("EMBED_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
        embed_api_key=_env("EMBED_API_KEY", "ollama"),
        embed_model=_env("EMBED_MODEL", "nomic-embed-text"),
        data_dir=Path(_env("DATA_DIR", "data")),
        github_token=_env("GITHUB_TOKEN"),
        triage_api_key=_env("TRIAGE_API_KEY"),
        # If unset, review links stop working after a restart.
        approval_secret=_env("APPROVAL_SECRET") or _FALLBACK_SECRET,
        public_base_url=_env("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/"),
        allowed_labels=labels,
        project_name=_env("PROJECT_NAME", "this project"),
        top_k=int(_env("TOP_K", "4")),
        max_agent_steps=int(_env("MAX_AGENT_STEPS", "5")),
    )

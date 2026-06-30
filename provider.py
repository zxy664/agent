"""
Provider — reads model configuration from a .env file and creates
the appropriate LLM client (Anthropic or OpenAI-compatible).

Configuration (in .env):
    MODEL_API_KEY      API key or token for the model service.
    MODEL_BASE_URL     API base URL (optional — uses SDK default if omitted).
    MODEL_NAME         Model ID (defaults to claude-sonnet-4-6).
    MODEL_PROTOCOL     "anthropic" | "openai" (auto-detected if omitted).

Protocol auto-detection (when MODEL_PROTOCOL is not set):
    - Model names starting with gpt-/o1/o3/o4/deepseek/qwen/glm/... → openai
    - Base URL containing "openai"                                → openai
    - Everything else                                             → anthropic

Usage:
    from provider import Provider

    Provider.get_client()     # Anthropic or OpenAI client (auto)
    Provider.get_model()      # Model name from config
    Provider.get_protocol()   # "anthropic" or "openai"
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

# ---------------------------------------------------------------------------
# Protocol type
# ---------------------------------------------------------------------------

ProtocolType = Literal["anthropic", "openai"]

# ---------------------------------------------------------------------------
# Try to import python-dotenv; fall back to manual .env parsing if absent.
# ---------------------------------------------------------------------------

try:
    from dotenv import load_dotenv as _load_dotenv

    _HAS_DOTENV = True
except ImportError:
    _HAS_DOTENV = False


def _manual_load_dotenv(path: Path) -> None:
    """Minimal .env parser — handles KEY=VALUE and KEY="value" lines."""
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            if key not in os.environ:
                os.environ[key] = value


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Holds the resolved model configuration."""

    api_key: str
    base_url: str
    model_name: str
    protocol: ProtocolType = "anthropic"


# ---------------------------------------------------------------------------
# Protocol auto-detection heuristics
# ---------------------------------------------------------------------------

# Model name prefixes that indicate an OpenAI-compatible endpoint.
_OPENAI_MODEL_PREFIXES = (
    "gpt-", "o1", "o3", "o4", "chatgpt-",
    "deepseek", "qwen", "glm", "ernie", "hunyuan",
    "yi-", "moonshot", "abab", "baichuan", "minimax",
    "doubao", "skylark", "xunfei", "spark-",
)


def _detect_protocol(model_name: str, base_url: str) -> ProtocolType:
    """Auto-detect the API protocol from model name and base URL."""
    model_lower = model_name.lower()
    url_lower = base_url.lower()

    # Explicit env override
    explicit = os.environ.get("MODEL_PROTOCOL", "").lower()
    if explicit in ("anthropic", "openai"):
        return explicit  # type: ignore[return-value]

    # Check model name
    for prefix in _OPENAI_MODEL_PREFIXES:
        if model_lower.startswith(prefix):
            return "openai"

    # Check base URL
    if "openai" in url_lower:
        return "openai"

    return "anthropic"


# ============================================================================
# Provider
# ============================================================================


class Provider:
    """Central access point for model configuration and LLM client.

    Reads configuration from a ``.env`` file in the project root on first
    access.  Environment variables take precedence over the .env file
    (12-factor style).

    Supported .env keys::

        MODEL_API_KEY     API key or token for the model service.
        MODEL_BASE_URL    Base URL of the API endpoint (optional).
        MODEL_NAME        Model identifier.
        MODEL_PROTOCOL    "anthropic" or "openai" (auto-detected if omitted).

    The actual client is created lazily — call ``get_client()`` once
    config is available.  Call ``reload()`` to pick up .env changes.
    """

    _config: Optional[ModelConfig] = None
    _client: Any = None  # Anthropic or OpenAI client
    _dotenv_path: Optional[Path] = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    @classmethod
    def _ensure_loaded(cls) -> None:
        """Load .env and resolve config if not already done."""
        if cls._config is not None:
            return

        project_root = Path(__file__).resolve().parent
        dotenv_path = project_root / ".env"
        cls._dotenv_path = dotenv_path

        if _HAS_DOTENV:
            _load_dotenv(dotenv_path=dotenv_path, override=False)
        else:
            _manual_load_dotenv(dotenv_path)

        model_name = os.environ.get("MODEL_NAME", "claude-sonnet-4-6")
        base_url = os.environ.get("MODEL_BASE_URL", "")
        api_key = os.environ.get("MODEL_API_KEY", "")

        cls._config = ModelConfig(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            protocol=_detect_protocol(model_name, base_url),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def reload(cls) -> None:
        """Force re-reading the .env file and re-resolving config."""
        cls._config = None
        cls._client = None
        cls._ensure_loaded()

    @classmethod
    def get_config(cls) -> ModelConfig:
        """Return the resolved ModelConfig."""
        cls._ensure_loaded()
        assert cls._config is not None
        return cls._config

    @classmethod
    def get_model(cls) -> str:
        """Return the model name, e.g. 'claude-sonnet-4-6' or 'gpt-4o'."""
        return cls.get_config().model_name

    @classmethod
    def get_protocol(cls) -> ProtocolType:
        """Return the detected protocol: "anthropic" or "openai"."""
        return cls.get_config().protocol

    @classmethod
    def get_client(cls) -> Any:
        """Return the configured LLM client (Anthropic or OpenAI).

        Created lazily and cached.  Call ``reload()`` first if config
        has changed.
        """
        cls._ensure_loaded()
        if cls._client is not None:
            return cls._client

        cfg = cls._config
        assert cfg is not None

        kwargs: dict[str, Any] = {}
        if cfg.api_key:
            kwargs["api_key"] = cfg.api_key
        if cfg.base_url:
            kwargs["base_url"] = cfg.base_url

        if cfg.protocol == "openai":
            from openai import OpenAI

            cls._client = OpenAI(**kwargs)
        else:
            from anthropic import Anthropic

            cls._client = Anthropic(**kwargs)

        return cls._client

    @classmethod
    def is_configured(cls) -> bool:
        """Return True if at least an API key has been provided."""
        cfg = cls.get_config()
        return bool(cfg.api_key)


# ============================================================================
# Module-level convenience re-exports
# ============================================================================

get_client = Provider.get_client
get_model = Provider.get_model
get_config = Provider.get_config
get_protocol = Provider.get_protocol
reload = Provider.reload
is_configured = Provider.is_configured

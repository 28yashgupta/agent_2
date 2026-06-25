"""Central configuration with multi-provider LLM support.

Chat/completions can run on any of: Gemini, OpenAI, Anthropic (Claude) — all via the
OpenAI-compatible SDK. Providers are tried in priority order and the app automatically
falls back to the next one when a provider is unavailable (no key, error, or out of
credits).

Embeddings (Agent 2) are only supported by OpenAI and Gemini — Anthropic has no
embeddings API, so it is skipped for the embedding step.

Set priority + keys in .env:
    LLM_PROVIDERS=gemini,openai,anthropic     # priority order (skips ones without a key)
    GEMINI_API_KEY=...      OPENAI_API_KEY=...      ANTHROPIC_API_KEY=...
"""
import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Provider:
    name: str
    api_key: str
    base_url: str | None
    model: str
    embed_model: str | None
    max_tokens: int | None


# preset endpoints/models per provider (all OpenAI-SDK compatible)
_PRESETS = {
    "gemini": dict(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        keys=["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        model_env="GEMINI_MODEL", model_default="gemini-2.5-flash",
        embed_env="EMBEDDING_MODEL", embed_default="gemini-embedding-001",
        max_tokens=None,
    ),
    "openai": dict(
        base_url=None,  # default OpenAI endpoint
        keys=["OPENAI_API_KEY"],
        model_env="OPENAI_MODEL", model_default="gpt-4o-mini",
        embed_env="OPENAI_EMBEDDING_MODEL", embed_default="text-embedding-3-small",
        max_tokens=None,
    ),
    "anthropic": dict(
        base_url="https://api.anthropic.com/v1/",
        keys=["ANTHROPIC_API_KEY", "CLAUDE_API_KEY"],
        model_env="ANTHROPIC_MODEL", model_default="claude-3-5-haiku-latest",
        embed_env=None, embed_default=None,   # Claude has no embeddings API
        max_tokens=4096,                       # Anthropic requires max_tokens
    ),
}


def _build_providers() -> list[Provider]:
    order = [x.strip().lower()
             for x in os.getenv("LLM_PROVIDERS", "gemini,openai,anthropic").split(",")
             if x.strip()]
    providers: list[Provider] = []
    for name in order:
        preset = _PRESETS.get(name)
        if not preset:
            continue
        key = ""
        for env_name in preset["keys"]:
            key = os.getenv(env_name) or key
        if not key:
            continue  # no key for this provider → skip it
        embed_model = None
        if preset["embed_default"]:
            embed_model = (os.getenv(preset["embed_env"]) if preset["embed_env"] else None) \
                or preset["embed_default"]
        providers.append(Provider(
            name=name,
            api_key=key,
            base_url=preset["base_url"],
            model=os.getenv(preset["model_env"], preset["model_default"]),
            embed_model=embed_model,
            max_tokens=preset["max_tokens"],
        ))
    return providers


class Settings:
    # --- LLM behaviour (shared across providers) -----------------------
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    # Gemini 2.5 "thinks" by default (slow). "none" disables it; only applied to Gemini.
    LLM_REASONING_EFFORT: str = os.getenv("LLM_REASONING_EFFORT", "none")

    # --- App ------------------------------------------------------------
    MAX_JD_CHARS: int = int(os.getenv("MAX_JD_CHARS", "8000"))
    MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "16"))

    # --- Skill Normalization (Agent 2: Graph RAG) ----------------------
    GRAPH_EDGE_THRESHOLD: float = float(os.getenv("GRAPH_EDGE_THRESHOLD", "0.78"))
    GRAPH_RESOLUTION: float = float(os.getenv("GRAPH_RESOLUTION", "1.0"))
    NORMALIZE_THRESHOLD: float = float(os.getenv("NORMALIZE_THRESHOLD", "0.90"))
    NAMING_BATCH: int = int(os.getenv("NAMING_BATCH", "25"))

    # --- Prevalence (Agent 3) ------------------------------------------
    PREVALENCE_METHOD: str = os.getenv("PREVALENCE_METHOD", "recency").lower()

    # --- Trend category (Agent 3) --------------------------------------
    TREND_SLOPE_BAND: float = float(os.getenv("TREND_SLOPE_BAND", "3.0"))
    TREND_LLM_ENABLED: bool = os.getenv("TREND_LLM_ENABLED", "true").lower() == "true"
    TREND_LLM_SCOPE: str = os.getenv("TREND_LLM_SCOPE", "all").lower()
    # Only evaluate the trend (stats + LLM) for skills mentioned MORE THAN this many
    # times in a scope. Low-demand skills are marked "Low volume" and skip the LLM
    # call — saves cost. Default 5 → a skill needs 6+ mentions to be evaluated.
    TREND_MIN_MENTIONS: int = int(os.getenv("TREND_MIN_MENTIONS", "5"))

    def __init__(self):
        self.providers: list[Provider] = _build_providers()

    @property
    def is_configured(self) -> bool:
        return bool(self.providers)

    @property
    def primary_model(self) -> str:
        return self.providers[0].model if self.providers else "none"

    @property
    def provider_names(self) -> list[str]:
        return [p.name for p in self.providers]

    @property
    def has_embeddings(self) -> bool:
        return any(p.embed_model for p in self.providers)


@lru_cache
def get_settings() -> "Settings":
    return Settings()

"""LLM access with automatic multi-provider fallback.

Chat calls try each configured provider (Gemini / OpenAI / Anthropic) in priority order
and fall back to the next when one fails (no key, error, rate limit, out of credits).
Embeddings try only providers that support them (OpenAI, Gemini) and pin to the first
that works so vector dimensions stay consistent within a run.
"""
from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from config import get_settings

_settings = get_settings()
_clients: dict[str, OpenAI] = {}
_gemini_effort_off = False     # set if Gemini rejects reasoning_effort
_embed_provider_name: str | None = None  # pin embeddings to one provider


def _client_for(p) -> OpenAI:
    if p.name not in _clients:
        _clients[p.name] = OpenAI(api_key=p.api_key, base_url=p.base_url, max_retries=2)
    return _clients[p.name]


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t[:4].lower() == "json":
            t = t[4:]
    return t.strip()


def _is_param_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in (
        "reasoning", "effort", "thinking", "unsupported parameter",
        "unexpected keyword", "unknown field", "unrecognized"))


def _chat_once(p, messages: list[dict]) -> str:
    """One chat call against a specific provider; returns raw content string."""
    global _gemini_effort_off
    client = _client_for(p)
    kwargs: dict[str, Any] = dict(
        model=p.model, temperature=_settings.LLM_TEMPERATURE, messages=messages,
    )
    if p.max_tokens:
        kwargs["max_tokens"] = p.max_tokens
    # response_format json mode: supported by Gemini & OpenAI (Anthropic relies on prompt)
    if p.name in ("gemini", "openai"):
        kwargs["response_format"] = {"type": "json_object"}

    effort = _settings.LLM_REASONING_EFFORT if (p.name == "gemini" and not _gemini_effort_off) else ""
    if effort:
        try:
            resp = client.chat.completions.create(reasoning_effort=effort, **kwargs)
        except Exception as exc:
            if not _is_param_error(exc):
                raise  # quota/auth/etc → let json_chat fall back to the next provider
            _gemini_effort_off = True  # endpoint rejected the param — stop sending it
            resp = client.chat.completions.create(**kwargs)
    else:
        resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or "{}"


def json_chat(system: str, user: str, *, retries: int = 1) -> dict[str, Any]:
    """Ask for JSON, parsing + retrying; fall back across providers on failure."""
    if not _settings.providers:
        raise RuntimeError("No LLM provider configured (set GEMINI_API_KEY, "
                           "OPENAI_API_KEY, or ANTHROPIC_API_KEY).")
    base_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_err: Exception | None = None
    for p in _settings.providers:
        messages = list(base_messages)
        for _ in range(retries + 1):
            try:
                content = _chat_once(p, messages)
            except Exception as exc:        # provider unavailable → next provider
                last_err = exc
                break
            try:
                return json.loads(_strip_fences(content))
            except json.JSONDecodeError as exc:
                last_err = exc
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Respond with valid JSON only."},
                ]
        # this provider failed (error or bad JSON) → try the next one
    raise ValueError(f"All LLM providers failed: {last_err}")


def embed(texts: list[str], *, batch_size: int = 100) -> list[list[float]]:
    """Embeddings via the first embedding-capable provider that works (pinned)."""
    global _embed_provider_name
    candidates = [p for p in _settings.providers if p.embed_model]
    if _embed_provider_name:
        candidates = ([p for p in candidates if p.name == _embed_provider_name]
                      or candidates)
    if not candidates:
        raise RuntimeError("No embedding-capable provider configured — Agent 2 needs an "
                           "OpenAI or Gemini key (Anthropic has no embeddings API).")
    last_err: Exception | None = None
    for p in candidates:
        try:
            client = _client_for(p)
            out: list[list[float]] = []
            for i in range(0, len(texts), batch_size):
                resp = client.embeddings.create(model=p.embed_model, input=texts[i:i + batch_size])
                out.extend(d.embedding for d in resp.data)
            _embed_provider_name = p.name  # pin for the rest of the run
            return out
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"All embedding providers failed: {last_err}")

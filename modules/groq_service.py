"""Secure Groq API integration service with model discovery and error handling."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

# Recommended Groq production chat models and conservative context char budgets
# to stay well within both context window and free-tier TPM limits.
KNOWN_PRODUCTION_MODELS: dict[str, dict[str, Any]] = {
    "llama-3.3-70b-versatile": {
        "label": "Llama 3.3 70B Versatile (Recommended)",
        "context_window": 131072,
        "char_budget": 14000,
    },
    "llama-3.1-8b-instant": {
        "label": "Llama 3.1 8B Instant (Fastest / Low Latency)",
        "context_window": 131072,
        "char_budget": 14000,
    },
    "openai/gpt-oss-120b": {
        "label": "OpenAI GPT-OSS 120B (Reasoning)",
        "context_window": 131072,
        "char_budget": 14000,
    },
    "openai/gpt-oss-20b": {
        "label": "OpenAI GPT-OSS 20B (High Throughput)",
        "context_window": 131072,
        "char_budget": 14000,
    },
}

_PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "gsk_your_key_here", "replace_me"}
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class GroqServiceError(Exception):
    """Structured exception for user-friendly Groq error reporting."""

    def __init__(self, message: str, code: str = "groq_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class GroqModelInfo:
    """Metadata for an available Groq model."""

    model_id: str
    owned_by: str
    context_window: Optional[int]
    active: bool


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely read a secret from Streamlit Cloud st.secrets when running inside Streamlit."""
    try:
        import streamlit as st
        from streamlit import runtime

        if not runtime.exists():
            return None
        val = st.secrets.get(key)
        if val is None:
            return None
        text = str(val).strip()
        return text or None
    except Exception:
        return None


def load_env_config() -> tuple[Optional[str], str]:
    """Load GROQ_API_KEY and GROQ_MODEL from .env / env vars, falling back to Streamlit secrets."""
    if _ENV_FILE.exists():
        load_dotenv(dotenv_path=_ENV_FILE, override=False)
    else:
        load_dotenv(override=False)

    raw_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if raw_key in _PLACEHOLDER_KEYS:
        raw_key = _read_streamlit_secret("GROQ_API_KEY") or ""
    api_key = None if raw_key in _PLACEHOLDER_KEYS else raw_key

    raw_model = (os.getenv("GROQ_MODEL") or "").strip()
    if not raw_model:
        raw_model = _read_streamlit_secret("GROQ_MODEL") or ""
    model = raw_model or DEFAULT_GROQ_MODEL
    return api_key, model


def get_model_char_budget(model_id: str) -> int:
    """Return a safe character budget for prompt context based on the selected model."""
    info = KNOWN_PRODUCTION_MODELS.get(model_id)
    if info:
        return int(info["char_budget"])
    return 12000


class GroqService:
    """Wrapper around the official Groq Python SDK."""

    def __init__(self, model: Optional[str] = None) -> None:
        api_key, env_model = load_env_config()
        self._api_key = api_key
        self.model = (model or env_model or DEFAULT_GROQ_MODEL).strip()
        self._client: Optional[Groq] = Groq(api_key=self._api_key) if self._api_key else None

    @property
    def is_configured(self) -> bool:
        """Return True if a non-placeholder GROQ_API_KEY is present."""
        return bool(self._api_key and self._client is not None)

    def _require_client(self) -> Groq:
        if not self.is_configured or self._client is None:
            raise GroqServiceError(
                "Groq API key is missing or still set to a placeholder. "
                "Add a valid GROQ_API_KEY to your .env file or environment variables and restart/reload.",
                code="missing_api_key",
            )
        return self._client

    def list_available_models(self) -> list[GroqModelInfo]:
        """Query the Groq API for chat-capable models accessible to this account."""
        client = self._require_client()
        try:
            response = client.models.list()
        except AuthenticationError as exc:
            raise GroqServiceError(
                "Authentication failed: your GROQ_API_KEY was rejected by Groq.",
                code="auth_error",
            ) from exc
        except RateLimitError as exc:
            raise GroqServiceError(
                "Groq rate limit reached while fetching models. Please try again shortly.",
                code="rate_limit",
            ) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise GroqServiceError(
                "Unable to connect to Groq API. Check your internet connection.",
                code="connection_error",
            ) from exc
        except Exception as exc:
            raise GroqServiceError(
                f"Failed to retrieve Groq models: {exc}",
                code="api_error",
            ) from exc

        models: list[GroqModelInfo] = []
        for item in getattr(response, "data", []) or []:
            model_id = getattr(item, "id", "")
            if not model_id:
                continue
            # Filter out speech-to-text / TTS / safety-only models for document chat selection
            lower_id = model_id.lower()
            if any(skip in lower_id for skip in ("whisper", "tts", "playai", "guard", "safeguard")):
                continue
            active = getattr(item, "active", True)
            if active is False:
                continue
            models.append(
                GroqModelInfo(
                    model_id=model_id,
                    owned_by=getattr(item, "owned_by", "unknown"),
                    context_window=getattr(item, "context_window", None),
                    active=bool(active),
                )
            )

        models.sort(key=lambda m: (m.model_id not in KNOWN_PRODUCTION_MODELS, m.model_id))
        return models

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1400,
        json_mode: bool = False,
        retries: int = 1,
    ) -> tuple[str, float]:
        """Execute a Groq chat completion and return (response_text, elapsed_seconds)."""
        client = self._require_client()
        # Reasoning models (e.g., openai/gpt-oss-20b) spend tokens on internal reasoning
        # before emitting final content; ensure sufficient budget so content isn't truncated.
        is_reasoning_model = any(
            tag in self.model.lower() for tag in ("gpt-oss", "deepseek-r1", "qwq")
        )
        effective_max_tokens = max(max_tokens, 3000) if is_reasoning_model else max_tokens
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Optional[Exception] = None
        for attempt in range(retries + 1):
            start = time.perf_counter()
            try:
                completion = client.chat.completions.create(**kwargs)
                elapsed = round(time.perf_counter() - start, 3)
                choice = completion.choices[0]
                content = (choice.message.content or "").strip()
                if not content:
                    reason = getattr(choice, "finish_reason", "unknown")
                    raise GroqServiceError(
                        f"Model '{self.model}' returned empty content (finish_reason={reason}).",
                        code="empty_response",
                    )
                return content, elapsed
            except AuthenticationError as exc:
                raise GroqServiceError(
                    "Invalid Groq API key. Please verify GROQ_API_KEY in your .env file.",
                    code="auth_error",
                ) from exc
            except (NotFoundError, BadRequestError) as exc:
                msg = str(exc)
                if "model" in msg.lower() or isinstance(exc, NotFoundError):
                    raise GroqServiceError(
                        f"Model '{self.model}' is unavailable or unsupported for this account. "
                        "Select an available model in Settings or update GROQ_MODEL in .env.",
                        code="model_unavailable",
                    ) from exc
                raise GroqServiceError(
                    f"Groq rejected the request: {msg}",
                    code="bad_request",
                ) from exc
            except RateLimitError as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise GroqServiceError(
                    "Groq API rate limit reached. Wait a moment and retry, or switch to "
                    "'llama-3.1-8b-instant' in Settings for higher throughput.",
                    code="rate_limit",
                ) from exc
            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(1.0)
                    continue
                raise GroqServiceError(
                    "Could not reach Groq servers. Check your internet connection and retry.",
                    code="connection_error",
                ) from exc
            except APIStatusError as exc:
                raise GroqServiceError(
                    f"Groq API returned status {exc.status_code}. Please try again.",
                    code="api_status_error",
                ) from exc
            except Exception as exc:
                raise GroqServiceError(
                    f"Unexpected error during Groq inference: {exc}",
                    code="unexpected_error",
                ) from exc

        raise GroqServiceError(f"Groq request failed: {last_exc}", code="groq_error")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1600,
    ) -> tuple[dict[str, Any], float]:
        """Execute a JSON-formatted Groq chat completion and parse the returned object."""
        try:
            raw_text, elapsed = self.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
        except GroqServiceError as exc:
            # Fallback if a specific model rejects response_format={"type": "json_object"}
            if exc.code == "bad_request":
                raw_text, elapsed = self.chat_completion(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=False,
                )
            else:
                raise

        parsed = _extract_json_object(raw_text)
        return parsed, elapsed


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from model output, stripping optional markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GroqServiceError(
            "The model returned a non-JSON response. Please retry your request.",
            code="invalid_json",
        ) from exc

    if not isinstance(data, dict):
        raise GroqServiceError(
            "Expected a JSON object from the model.",
            code="invalid_json",
        )
    return data

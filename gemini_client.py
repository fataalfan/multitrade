"""Shared Gemini Interactions API client wrapper using the official google-genai SDK."""

from __future__ import annotations

import logging
from typing import Any, Optional, Type, TypeVar
from google import genai
from pydantic import BaseModel

logger = logging.getLogger("xauusd_bot.gemini")

T = TypeVar("T", bound=BaseModel)


class GeminiStructuredClient:
    """Calls Gemini models via Interactions API with fast retry & automatic fallback."""

    def __init__(
        self,
        api_key: str,
        fallback_model: str = "gemini-3.5-flash-lite",
        client: Optional[Any] = None,
    ) -> None:
        if client is None and (not api_key or api_key == "your_gemini_api_key_here"):
            raise ValueError("GEMINI_API_KEY belum dikonfigurasi di .env atau environment.")
        self.fallback_model = fallback_model
        self._client = client or genai.Client(
            api_key=api_key,
            http_options={"timeout": 25000},
        )
        if client is None:
            self._configure_fast_retry()

    def _configure_fast_retry(self) -> None:
        """Keep Interactions SDK backoff short so M1/M5 cycles fail over quickly."""
        try:
            from google.genai._gaos.utils import BackoffStrategy, RetryConfig

            sdk_cfg = getattr(self._client.interactions, "sdk_configuration", None)
            if sdk_cfg is not None:
                sdk_cfg.retry_config = RetryConfig(
                    "backoff",
                    BackoffStrategy(400, 1200, 1.5, 2500),
                    retry_connection_errors=True,
                )
        except Exception:
            pass

    @staticmethod
    def _is_retryable_capacity_or_quota_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "429",
                "503",
                "too many requests",
                "too_many_requests",
                "resource_exhausted",
                "service_unavailable",
                "high demand",
                "quota",
            )
        )

    def _call_once(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        schema_model: Type[T],
        tools: Optional[list[dict[str, Any]]],
        temperature: float,
    ) -> T:
        kwargs: dict[str, Any] = {
            "model": model,
            "system_instruction": system_instruction,
            "input": prompt,
            "generation_config": {"temperature": temperature},
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema_model.model_json_schema(),
            },
        }
        if tools:
            kwargs["tools"] = tools

        interaction = self._client.interactions.create(**kwargs)
        if not interaction.output_text:
            raise RuntimeError(
                f"Gemini model '{model}' mengembalikan output_text kosong (status={interaction.status})."
            )
        return schema_model.model_validate_json(interaction.output_text)

    def generate_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        schema_model: Type[T],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.2,
    ) -> T:
        """Create a Gemini interaction enforcing structured JSON output with model fallback."""
        try:
            return self._call_once(
                model=model,
                system_instruction=system_instruction,
                prompt=prompt,
                schema_model=schema_model,
                tools=tools,
                temperature=temperature,
            )
        except Exception as exc:
            if (
                self.fallback_model
                and self.fallback_model != model
                and self._is_retryable_capacity_or_quota_error(exc)
            ):
                logger.warning(
                    "Model '%s' gagal (%s). Fallback otomatis ke '%s'.",
                    model,
                    type(exc).__name__,
                    self.fallback_model,
                )
                return self._call_once(
                    model=self.fallback_model,
                    system_instruction=system_instruction,
                    prompt=prompt,
                    schema_model=schema_model,
                    tools=tools,
                    temperature=temperature,
                )
            raise

    def generate_text(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str,
        temperature: float = 0.3,
    ) -> str:
        """Create a free-form text Gemini interaction with automatic fallback."""

        def _call(target_model: str) -> str:
            interaction = self._client.interactions.create(
                model=target_model,
                system_instruction=system_instruction,
                input=prompt,
                generation_config={"temperature": temperature},
            )
            if not interaction.output_text:
                raise RuntimeError(
                    f"Gemini model '{target_model}' mengembalikan output_text kosong (status={interaction.status})."
                )
            return str(interaction.output_text).strip()

        try:
            return _call(model)
        except Exception as exc:
            if (
                self.fallback_model
                and self.fallback_model != model
                and self._is_retryable_capacity_or_quota_error(exc)
            ):
                logger.warning(
                    "Model '%s' gagal (%s). Fallback teks ke '%s'.",
                    model,
                    type(exc).__name__,
                    self.fallback_model,
                )
                return _call(self.fallback_model)
            raise

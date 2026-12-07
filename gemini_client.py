"""Shared multi-provider AI client (Google GenAI Interactions API + Sumopod/OpenAI-compatible)."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
from typing import Any, Callable, Iterator, Optional, Type, TypeVar

import requests
from google import genai
from pydantic import BaseModel

logger = logging.getLogger("xauusd_bot.gemini")

T = TypeVar("T", bound=BaseModel)

# ----------------------------------------------------------------------------
# Token usage accounting hooks (wired by cost_governor.install_usage_sink)
# ----------------------------------------------------------------------------
UsageSink = Callable[[dict[str, Any]], None]
_usage_sink: Optional[UsageSink] = None
_current_agent: contextvars.ContextVar[tuple[str, str]] = contextvars.ContextVar(
    "llm_current_agent", default=("unknown", "")
)


def set_usage_sink(sink: Optional[UsageSink]) -> None:
    """Register a process-wide callback receiving every LLM call's token usage."""
    global _usage_sink
    _usage_sink = sink


@contextlib.contextmanager
def llm_agent(agent_id: str, purpose: str = "") -> Iterator[None]:
    """Tag all LLM calls inside this block with the calling agent for cost attribution."""
    token = _current_agent.set((agent_id, purpose))
    try:
        yield
    finally:
        _current_agent.reset(token)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def _report_usage(model: str, input_tokens: int, output_tokens: int, estimated: bool) -> None:
    sink = _usage_sink
    if sink is None:
        return
    agent_id, purpose = _current_agent.get()
    try:
        sink(
            {
                "agent_id": agent_id,
                "purpose": purpose,
                "model": model,
                "input_tokens": int(input_tokens or 0),
                "output_tokens": int(output_tokens or 0),
                "estimated": bool(estimated),
            }
        )
    except Exception as exc:  # accounting must never break trading
        logger.debug("Usage sink error: %s", exc)

SUMOPOD_BASE_URL = "https://ai.sumopod.com/v1"
GOOGLE_DEFAULT_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]


def resolve_provider_and_base_url(
    api_key: str,
    provider: str = "auto",
    base_url: str = "",
) -> tuple[str, str]:
    """Resolve effective provider ('google' or 'sumopod'/'openai') and optional OpenAI base URL."""
    prov = (provider or "auto").strip().lower()
    url = (base_url or "").strip().rstrip("/")
    key = (api_key or "").strip()

    if prov == "google":
        return "google", ""
    if prov == "sumopod":
        return "sumopod", url or SUMOPOD_BASE_URL
    if prov in {"openai", "custom", "openai_compat"}:
        return "openai", url or SUMOPOD_BASE_URL

    # Auto mode: explicit base_url -> openai-compat; sk-* key -> Sumopod; otherwise Google Gemini
    if url:
        return ("sumopod" if "sumopod" in url.lower() else "openai"), url
    if key.startswith("sk-"):
        return "sumopod", SUMOPOD_BASE_URL
    return "google", ""


def _strip_json_fences(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start and (start > 0 or end < len(txt) - 1):
        return txt[start : end + 1].strip()
    return txt


class _SchemaEchoError(ValueError):
    """Raised when an LLM returns the JSON Schema definition instead of filled data."""


def _describe_schema_field(prop: dict[str, Any], defs: dict[str, Any]) -> Any:
    if "$ref" in prop:
        ref_name = str(prop["$ref"]).split("/")[-1]
        prop = defs.get(ref_name, prop)
    if "enum" in prop and isinstance(prop["enum"], list):
        return " | ".join(str(x) for x in prop["enum"])
    if "anyOf" in prop and isinstance(prop["anyOf"], list):
        parts = []
        nullable = False
        for opt in prop["anyOf"]:
            if isinstance(opt, dict) and opt.get("type") == "null":
                nullable = True
            elif isinstance(opt, dict):
                parts.append(_describe_schema_field(opt, defs))
        base = parts[0] if len(parts) == 1 else parts
        return f"{base} (or null)" if nullable and not isinstance(base, (dict, list)) else base
    t = prop.get("type")
    if t == "boolean":
        return False
    if t in ("number", "float"):
        return 0.0
    if t == "integer":
        return 0
    if t == "array":
        return []
    if t == "object":
        return {}
    return str(prop.get("description") or "string")[:80]


def _build_json_template_instruction(schema_model: Type[BaseModel]) -> str:
    schema = schema_model.model_json_schema()
    props = schema.get("properties") or {}
    defs = schema.get("$defs") or {}
    template: dict[str, Any] = {}
    field_notes: list[str] = []
    for key, prop in props.items():
        if not isinstance(prop, dict):
            continue
        template[key] = _describe_schema_field(prop, defs)
        desc = str(prop.get("description") or "").strip()
        if desc:
            field_notes.append(f"- {key}: {desc}")
    notes_block = ("\nField notes:\n" + "\n".join(field_notes)) if field_notes else ""
    return (
        "CRITICAL OUTPUT FORMAT:\n"
        "Respond ONLY with a single raw JSON DATA OBJECT (no markdown fences, no commentary) "
        "filling in actual values for these exact keys:\n"
        f"{json.dumps(template, ensure_ascii=False, indent=2)}"
        f"{notes_block}\n"
        'NEVER echo a JSON Schema (do NOT output top-level keys like "properties", "$defs", "required", "title", or "description" unless listed above).'
    )


def _extract_model_dict(raw_text: str, schema_model: Type[BaseModel]) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    expected_keys = set(schema_model.model_fields.keys())
    # Unwrap common proxy/assistant wrappers like {"data": {...}} or {"TradeSignal": {...}}
    for wrapper_key in ("data", "result", "output", "response", schema_model.__name__):
        inner = obj.get(wrapper_key)
        if isinstance(inner, dict) and (set(inner.keys()) & expected_keys):
            obj = inner
            break
    # Detect echoed JSON Schema (`{"description": ..., "properties": {...}, "type": "object"}`)
    if not (set(obj.keys()) & expected_keys) and ("properties" in obj or ("description" in obj and "type" in obj)):
        raise _SchemaEchoError("Model returned JSON Schema definition instead of data.")
    return obj


class GeminiStructuredClient:
    """Calls Google Gemini or OpenAI-compatible gateways (e.g., Sumopod) with structured JSON & fallback."""

    def __init__(
        self,
        api_key: str,
        fallback_model: str = "gemini-3.5-flash-lite",
        client: Optional[Any] = None,
        provider: str = "auto",
        base_url: str = "",
    ) -> None:
        clean_key = (api_key or "").strip()
        if client is None and (not clean_key or clean_key == "your_gemini_api_key_here"):
            raise ValueError("API Key AI (GEMINI_API_KEY) belum dikonfigurasi di .env atau Web Dashboard.")
        self.api_key = clean_key
        self.fallback_model = fallback_model
        self.provider, self.base_url = resolve_provider_and_base_url(
            clean_key, provider=provider, base_url=base_url
        )
        self.is_openai_compat = bool(self.base_url) and client is None
        self._client = None

        if client is not None:
            self._client = client
        elif not self.is_openai_compat:
            self._client = genai.Client(
                api_key=clean_key,
                http_options={"timeout": 25000},
            )
            self._configure_fast_retry()

    def _interactions_create(self, **kwargs: Any) -> Any:
        """Call the Interactions API and forward token usage to the cost ledger."""
        interaction = self._client.interactions.create(**kwargs)
        model = str(kwargs.get("model") or "")
        usage = getattr(interaction, "usage", None)
        tin = getattr(usage, "total_input_tokens", None) if usage is not None else None
        tout = getattr(usage, "total_output_tokens", None) if usage is not None else None
        tthought = getattr(usage, "total_thought_tokens", None) if usage is not None else None
        if isinstance(tin, (int, float)) or isinstance(tout, (int, float)):
            _report_usage(
                model,
                int(tin or 0),
                int(tout or 0) + int(tthought or 0) if isinstance(tthought, (int, float)) else int(tout or 0),
                estimated=False,
            )
        else:
            raw_in = str(kwargs.get("input") or "") + str(kwargs.get("system_instruction") or "")
            _report_usage(
                model,
                _estimate_tokens(raw_in),
                _estimate_tokens(str(getattr(interaction, "output_text", "") or "")),
                estimated=True,
            )
        return interaction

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
                "404",
                "too many requests",
                "too_many_requests",
                "resource_exhausted",
                "service_unavailable",
                "high demand",
                "quota",
                "not_found",
                "not found",
                "does not exist",
                "model_not_found",
                "unsupported",
            )
        )

    @staticmethod
    def _extract_interaction_text(interaction: Any) -> str:
        txt = getattr(interaction, "output_text", None)
        if txt:
            return str(txt).strip()
        outputs = getattr(interaction, "outputs", None) or []
        parts: list[str] = []
        for out in outputs:
            t = getattr(out, "text", None)
            if t:
                parts.append(str(t))
                continue
            content = getattr(out, "content", None) or []
            if isinstance(content, list):
                for item in content:
                    it = getattr(item, "text", None) or (item.get("text") if isinstance(item, dict) else None)
                    if it:
                        parts.append(str(it))
        return "\n".join(p.strip() for p in parts if str(p).strip()).strip()

    @staticmethod
    def list_available_models(
        api_key: str,
        provider: str = "auto",
        base_url: str = "",
    ) -> dict[str, Any]:
        """Fetch live models list from Sumopod/OpenAI-compatible endpoint or Google Gemini."""
        prov, url = resolve_provider_and_base_url(api_key, provider=provider, base_url=base_url)
        clean_key = (api_key or "").strip()
        if url:
            if not clean_key:
                raise ValueError("API Key wajib diisi untuk memuat daftar model.")
            resp = requests.get(
                f"{url}/models",
                headers={"Authorization": f"Bearer {clean_key}"},
                timeout=15,
            )
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            payload = resp.json()
            rows = payload.get("data") if isinstance(payload, dict) else payload
            models = sorted(
                {
                    str(item.get("id") or item.get("name") or "").strip()
                    for item in (rows or [])
                    if isinstance(item, dict) and (item.get("id") or item.get("name"))
                }
            )
            return {"provider": prov, "base_url": url, "models": models}

        models_out: list[str] = list(GOOGLE_DEFAULT_MODELS)
        if clean_key and clean_key != "your_gemini_api_key_here":
            try:
                cli = genai.Client(api_key=clean_key, http_options={"timeout": 12000})
                fetched = []
                for m in cli.models.list():
                    name = str(getattr(m, "name", "") or "").replace("models/", "").strip()
                    if name and "gemini" in name.lower():
                        fetched.append(name)
                if fetched:
                    models_out = sorted(set(models_out + fetched))
            except Exception:
                pass
        return {"provider": "google", "base_url": "", "models": models_out}

    def _openai_chat(
        self,
        *,
        model: str,
        system_instruction: str,
        prompt: str = "",
        messages: Optional[list[dict[str, str]]] = None,
        temperature: float,
        json_mode: bool = False,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        chat_msgs: list[dict[str, str]] = [{"role": "system", "content": system_instruction}]
        if messages:
            for m in messages:
                role = "assistant" if str(m.get("role", "user")).lower() in ("assistant", "model") else "user"
                content = str(m.get("content") or "").strip()
                if content:
                    chat_msgs.append({"role": role, "content": content})
        elif prompt:
            chat_msgs.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": chat_msgs,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        # Some models on OpenAI-compatible proxies reject response_format=json_object -> retry cleanly without it
        if json_mode and resp.status_code == 400 and "response_format" in resp.text.lower():
            payload.pop("response_format", None)
            resp = requests.post(url, headers=headers, json=payload, timeout=30)

        if not resp.ok:
            raise RuntimeError(f"Error code: {resp.status_code} ({self.provider}) - {resp.text[:400]}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Model '{model}' ({self.provider}) mengembalikan choices kosong.")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "") for part in content if isinstance(part, dict)
            )
        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict) and (usage.get("prompt_tokens") or usage.get("completion_tokens")):
            _report_usage(
                model,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                estimated=False,
            )
        else:
            _report_usage(
                model,
                _estimate_tokens(json.dumps(chat_msgs)),
                _estimate_tokens(str(content or "")),
                estimated=True,
            )
        if not content:
            raise RuntimeError(f"Model '{model}' ({self.provider}) mengembalikan content kosong.")
        return str(content).strip()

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
        if self.is_openai_compat:
            format_guide = _build_json_template_instruction(schema_model)
            strict_sys = f"{system_instruction}\n\n{format_guide}"
            raw_json = self._openai_chat(
                model=model,
                system_instruction=strict_sys,
                prompt=prompt,
                temperature=temperature,
                json_mode=True,
            )
            try:
                parsed = _extract_model_dict(raw_json, schema_model)
                return schema_model.model_validate(parsed)
            except Exception as first_err:
                retry_prompt = (
                    f"{prompt}\n\n"
                    f"PREVIOUS RESPONSE FAILED VALIDATION ({type(first_err).__name__}: {str(first_err)[:220]}).\n"
                    "You MUST output ONLY a single valid JSON data object with filled values for keys: "
                    f"{list(schema_model.model_fields.keys())}. Do NOT return a schema."
                )
                raw_retry = self._openai_chat(
                    model=model,
                    system_instruction=strict_sys,
                    prompt=retry_prompt,
                    temperature=min(temperature, 0.1),
                    json_mode=True,
                )
                parsed_retry = _extract_model_dict(raw_retry, schema_model)
                return schema_model.model_validate(parsed_retry)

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

        interaction = self._interactions_create(**kwargs)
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
        """Create a model interaction enforcing structured JSON output with automatic fallback."""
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
        """Create a free-form text AI interaction with automatic fallback."""

        def _call(target_model: str) -> str:
            if self.is_openai_compat:
                return self._openai_chat(
                    model=target_model,
                    system_instruction=system_instruction,
                    prompt=prompt,
                    temperature=temperature,
                    json_mode=False,
                )
            interaction = self._interactions_create(
                model=target_model,
                system_instruction=system_instruction,
                input=prompt,
                generation_config={"temperature": temperature},
            )
            out_txt = self._extract_interaction_text(interaction)
            if not out_txt:
                raise RuntimeError(
                    f"Gemini model '{target_model}' mengembalikan output_text kosong (status={getattr(interaction, 'status', None)})."
                )
            return out_txt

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

    def generate_chat(
        self,
        *,
        model: str,
        system_instruction: str,
        messages: list[dict[str, str]],
        temperature: float = 0.4,
    ) -> str:
        """Send a true multi-turn conversation with automatic fallback."""
        clean_msgs = [
            {
                "role": "assistant"
                if str(m.get("role", "user")).lower() in ("assistant", "model")
                else "user",
                "content": str(m.get("content") or "").strip(),
            }
            for m in messages
            if str(m.get("content") or "").strip()
        ]
        if not clean_msgs:
            raise ValueError("Riwayat pesan chat kosong.")

        def _transcript() -> str:
            if len(clean_msgs) == 1:
                return clean_msgs[0]["content"]
            lines = [
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in clean_msgs[:-1]
            ]
            return (
                "### RIWAYAT PERCAKAPAN SEBELUMNYA ###\n"
                + "\n".join(lines)
                + f"\n\n### PESAN USER TERBARU ###\n{clean_msgs[-1]['content']}"
            )

        def _call(target_model: str) -> str:
            if self.is_openai_compat:
                return self._openai_chat(
                    model=target_model,
                    system_instruction=system_instruction,
                    messages=clean_msgs,
                    temperature=temperature,
                    json_mode=False,
                )
            if len(clean_msgs) > 1:
                steps = [
                    {
                        "type": "model_output" if m["role"] == "assistant" else "user_input",
                        "content": [{"type": "text", "text": m["content"]}],
                    }
                    for m in clean_msgs
                ]
                try:
                    interaction = self._interactions_create(
                        model=target_model,
                        system_instruction=system_instruction,
                        input=steps,
                        generation_config={"temperature": temperature},
                    )
                    out_txt = self._extract_interaction_text(interaction)
                    if out_txt:
                        return out_txt
                except Exception as step_exc:
                    if self._is_retryable_capacity_or_quota_error(step_exc):
                        raise
            interaction = self._interactions_create(
                model=target_model,
                system_instruction=system_instruction,
                input=_transcript(),
                generation_config={"temperature": temperature},
            )
            out_txt = self._extract_interaction_text(interaction)
            if not out_txt:
                raise RuntimeError(
                    f"Gemini model '{target_model}' mengembalikan output_text kosong (status={getattr(interaction, 'status', None)})."
                )
            return out_txt

        try:
            return _call(model)
        except Exception as exc:
            if (
                self.fallback_model
                and self.fallback_model != model
                and self._is_retryable_capacity_or_quota_error(exc)
            ):
                logger.warning(
                    "Model '%s' gagal (%s). Fallback chat ke '%s'.",
                    model,
                    type(exc).__name__,
                    self.fallback_model,
                )
                return _call(self.fallback_model)
            raise

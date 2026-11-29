"""
Cliente LLM unificado 100% OpenAI, configurable via proxy LiteLLM o directo.

DECISIONES IMPORTANTES:
1. Si LITELLM_USE_PROXY=true, llamamos al proxy via OpenAI SDK (OpenAI-compat).
   Modelo = alias del proxy (`fast-agent`, `mid-agent`, `synthesis-agent`, `critic-agent`).
   `max_retries=0` en el SDK para evitar cascada de reintentos con `num_retries` de LiteLLM.
2. Si LITELLM_USE_PROXY=false (recomendado en GitHub Actions, sin Docker),
   llamamos directamente a la API oficial de OpenAI via el SDK `openai.OpenAI`
   (sin depender de `litellm`), usando `max_completion_tokens` en GPT-5/GPT-6
   y cadena nativa de fallbacks (`DIRECT_FALLBACK_MAP`).
3. Restricciones de sampling en modelos OpenAI GPT-6 / GPT-5:
   - `gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6.1-sol`, `gpt-6-astra`, `gpt-5.5`, `gpt-5`
     rechazan `temperature` y rechazan `reasoning_effort="none"`.
   - `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6-sol` solo aceptan `temperature` cuando
     `reasoning_effort == "none"`.
4. Telemetria de coste y tokens: cada llamada registra `prompt_tokens`,
   `cached_tokens`, `completion_tokens`, `reasoning_tokens`, modelo efectivo y
   coste estimado en USD en un `RunCostTracker` thread-safe.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Any, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)

LITELLM_USE_PROXY = os.getenv("LITELLM_USE_PROXY", "true").lower() == "true"
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-1234")

# Mapping alias -> modelo OpenAI primario (escenario balanceado 100% OpenAI)
DIRECT_MODEL_MAP: dict[str, str] = {
    "fast-agent":      "openai/gpt-6-luna",
    "mid-agent":       "openai/gpt-6.2-sol",
    "synthesis-agent": "openai/gpt-6.2-sol",
    "critic-agent":    "openai/gpt-6.1-terra",
}

# Cadena de fallbacks en modo directo (replica config/litellm_config.yaml sin Docker)
DIRECT_FALLBACK_MAP: dict[str, str] = {
    "fast-agent":      "openai/gpt-5.4-nano",
    "mid-agent":       "openai/gpt-6.1-terra",
    "synthesis-agent": "openai/gpt-6.1-sol",
    "critic-agent":    "openai/gpt-5.4-mini",
}

# Nivel de razonamiento por alias (acota tokens de thinking en GPT-6)
DIRECT_REASONING_EFFORT: dict[str, str] = {
    "fast-agent":      "none",
    "mid-agent":       "low",
    "synthesis-agent": "medium",
    "critic-agent":    "low",
}

# Modelos que NUNCA aceptan temperature/top_p (independientemente de reasoning_effort)
ALWAYS_NO_SAMPLING_MODELS = (
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.2",
    "gpt-5.1",
    "gpt-5",
    "o3",
)

# Modelos con reasoning hibrido: aceptan temperature SOLO con reasoning_effort == "none"
CONDITIONAL_SAMPLING_MODELS = (
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-5.4-nano",
)

# Prefijos de modelos OpenAI que exigen `max_completion_tokens` en lugar de `max_tokens`
MAX_COMPLETION_TOKENS_PREFIXES = ("gpt-6", "gpt-5", "o1", "o3", "o4")

# Tarifas oficiales OpenAI nov 2026 (USD por 1M de tokens):
# (input, cached_input, output)
MODEL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-sol":   (2.00, 0.10, 10.00),
    "gpt-6.1-sol":   (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-astra":   (10.00, 1.00, 50.00),
    "gpt-6-sol":     (2.00, 0.20, 10.00),
    "gpt-6-luna":    (0.10, 0.01, 0.50),
    "gpt-5.5":       (5.00, 0.50, 30.00),
    "gpt-5.4":       (2.50, 0.25, 15.00),
    "gpt-5.4-mini":  (0.75, 0.075, 4.50),
    "gpt-5.4-nano":  (0.20, 0.02, 1.25),
    "gpt-5-mini":    (0.25, 0.025, 2.00),
    "gpt-5-nano":    (0.05, 0.005, 0.40),
    "gpt-4o":        (2.50, 1.25, 10.00),
    "gpt-4o-mini":   (0.15, 0.075, 0.60),
}


def _strip_provider_prefix(model_id: str) -> str:
    return model_id.split("/", 1)[-1] if "/" in model_id else model_id


def _uses_max_completion_tokens(model_id: str) -> bool:
    clean = _strip_provider_prefix(model_id).lower()
    return any(clean.startswith(p) for p in MAX_COMPLETION_TOKENS_PREFIXES)


def _allows_sampling(model_id: str, reasoning_effort: Optional[str] = None) -> bool:
    """Devuelve True solo si el modelo + reasoning_effort acepta temperature."""
    clean = _strip_provider_prefix(model_id).lower()
    if any(clean.startswith(m) for m in CONDITIONAL_SAMPLING_MODELS):
        return reasoning_effort == "none"
    if any(clean.startswith(m) for m in ALWAYS_NO_SAMPLING_MODELS):
        return False
    return True


def _model_blocks_sampling(model_id: str, reasoning_effort: Optional[str] = None) -> bool:
    """Inverso de _allows_sampling (compatibilidad con callers previos)."""
    return not _allows_sampling(model_id, reasoning_effort)


def estimate_call_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Calcula el coste estimado en USD de una llamada OpenAI."""
    clean = _strip_provider_prefix(model_id or "").lower()
    pricing = None
    if clean in MODEL_PRICING_PER_M:
        pricing = MODEL_PRICING_PER_M[clean]
    else:
        for key in sorted(MODEL_PRICING_PER_M, key=len, reverse=True):
            if clean.startswith(key):
                pricing = MODEL_PRICING_PER_M[key]
                break
    if pricing is None:
        return 0.0
    p_in, p_cached, p_out = pricing
    cached = max(0, min(cached_tokens, prompt_tokens))
    uncached = max(0, prompt_tokens - cached)
    return (uncached * p_in + cached * p_cached + max(0, completion_tokens) * p_out) / 1_000_000.0


def _extract_usage(resp: Any) -> dict[str, int]:
    """Extrae tokens (incluyendo cached y reasoning) de una respuesta OpenAI/LiteLLM."""
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
        }

    def _get(obj: Any, attr: str, default: int = 0) -> int:
        val = obj.get(attr, default) if isinstance(obj, dict) else getattr(obj, attr, default)
        try:
            return int(val or 0)
        except (TypeError, ValueError):
            return default

    prompt_details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens_details", None)
    )
    completion_details = (
        usage.get("completion_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens_details", None)
    )

    return {
        "prompt_tokens": _get(usage, "prompt_tokens"),
        "cached_tokens": _get(prompt_details, "cached_tokens") if prompt_details else 0,
        "completion_tokens": _get(usage, "completion_tokens"),
        "reasoning_tokens": _get(completion_details, "reasoning_tokens") if completion_details else 0,
    }


# ============================================================
# Telemetria thread-safe de uso y coste por run
# ============================================================
class RunCostTracker:
    """Acumulador thread-safe de tokens y coste USD por agente durante un run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._calls: int = 0
            self._input_tokens: int = 0
            self._cached_tokens: int = 0
            self._output_tokens: int = 0
            self._reasoning_tokens: int = 0
            self._cost_usd: float = 0.0
            self._by_agent: dict[str, dict[str, Any]] = {}
            self._fallbacks: list[dict[str, str]] = []

    def record(
        self,
        agent: str,
        model_alias: str,
        actual_model: str,
        usage: dict[str, int],
    ) -> float:
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("cached_tokens", 0) or 0)
        o_tok = int(usage.get("completion_tokens", 0) or 0)
        r_tok = int(usage.get("reasoning_tokens", 0) or 0)
        expected = _strip_provider_prefix(DIRECT_MODEL_MAP.get(model_alias, model_alias))
        resolved_model = _strip_provider_prefix(actual_model or expected)
        call_cost = estimate_call_cost_usd(resolved_model, p_tok, o_tok, c_tok)
        fallback_used = bool(
            actual_model
            and expected
            and not resolved_model.lower().startswith(expected.lower())
        )

        with self._lock:
            self._calls += 1
            self._input_tokens += p_tok
            self._cached_tokens += c_tok
            self._output_tokens += o_tok
            self._reasoning_tokens += r_tok
            self._cost_usd += call_cost

            bucket = self._by_agent.setdefault(
                agent,
                {
                    "model_alias": model_alias,
                    "models_seen": [],
                    "calls": 0,
                    "input_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += p_tok
            bucket["cached_tokens"] += c_tok
            bucket["output_tokens"] += o_tok
            bucket["reasoning_tokens"] += r_tok
            bucket["cost_usd"] = round(bucket["cost_usd"] + call_cost, 6)
            if resolved_model and resolved_model not in bucket["models_seen"]:
                bucket["models_seen"].append(resolved_model)

            if fallback_used:
                self._fallbacks.append({
                    "agent": agent,
                    "expected": expected,
                    "actual": resolved_model,
                })
                logger.warning(
                    "[%s] Fallback detectado: esperado=%s, real=%s",
                    agent, expected, resolved_model,
                )
        return call_cost

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "llm_calls": self._calls,
                "input_tokens": self._input_tokens,
                "cached_tokens": self._cached_tokens,
                "output_tokens": self._output_tokens,
                "reasoning_tokens": self._reasoning_tokens,
                "estimated_cost_usd": round(self._cost_usd, 6),
                "by_agent": {k: dict(v) for k, v in self._by_agent.items()},
                "fallbacks": list(self._fallbacks),
            }


COST_TRACKER = RunCostTracker()


# Clientes OpenAI singleton (proxy LiteLLM y directo oficial OpenAI)
_proxy_client: Optional[OpenAI] = None
_direct_client: Optional[OpenAI] = None
_client_lock = threading.Lock()


def _get_proxy_client() -> OpenAI:
    global _proxy_client
    with _client_lock:
        if _proxy_client is None:
            _proxy_client = OpenAI(
                base_url=LITELLM_BASE_URL,
                api_key=LITELLM_MASTER_KEY,
                timeout=180.0,
                # Sin reintentos en SDK: el router de LiteLLM ya gestiona
                # `num_retries` y fallbacks (evita cascada de 3x4=12 intentos).
                max_retries=0,
            )
        return _proxy_client


def _get_direct_client() -> OpenAI:
    global _direct_client
    with _client_lock:
        if _direct_client is None:
            _direct_client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY", ""),
                timeout=180.0,
                max_retries=2,
            )
        return _direct_client


def compact_json_no_nulls(data: Any) -> str:
    """Serializa dict/list en JSON compacto eliminando claves con valor None."""
    def _prune(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _prune(v) for k, v in obj.items() if v is not None}
        if isinstance(obj, list):
            return [_prune(v) for v in obj if v is not None]
        return obj

    return json.dumps(_prune(data), separators=(",", ":"), default=str)


class BaseAgent:
    """
    Clase base para todos los agentes OpenAI.
    `model_alias` coincide con un `model_name` de `config/litellm_config.yaml`
    en modo proxy, o con una clave de `DIRECT_MODEL_MAP` en modo directo.
    """

    def __init__(
        self,
        name: str,
        model_alias: str,
        system_prompt: str,
        cache_system: bool = False,
        reasoning_effort: Optional[str] = None,
    ):
        self.name = name
        self.model_alias = model_alias
        self.system_prompt = system_prompt
        self.cache_system = cache_system
        self.reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else DIRECT_REASONING_EFFORT.get(model_alias)
        )

    # ------------------------------------------------------------------
    def call(
        self,
        user_message: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        if LITELLM_USE_PROXY:
            return self._call_proxy(
                user_message, temperature, max_tokens, system_prompt, json_mode=json_mode,
            )
        return self._call_direct(
            user_message, temperature, max_tokens, system_prompt, json_mode=json_mode,
        )

    def _build_kwargs(
        self,
        model: str,
        underlying_model: str,
        user_message: str,
        temperature: float,
        max_tokens: int,
        system_prompt: Optional[str],
        json_mode: bool,
        *,
        is_direct: bool = False,
    ) -> dict[str, Any]:
        sys_text = system_prompt or self.system_prompt
        api_model = _strip_provider_prefix(model) if is_direct else model
        kwargs: dict[str, Any] = {
            "model": api_model,
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_message},
            ],
        }
        # OpenAI directo exige `max_completion_tokens` en GPT-5/GPT-6;
        # el proxy LiteLLM traduce `max_tokens` automaticamente.
        if is_direct and _uses_max_completion_tokens(underlying_model):
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens

        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if _allows_sampling(underlying_model, self.reasoning_effort):
            kwargs["temperature"] = temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _call_proxy(
        self,
        user_message: str,
        temperature: float,
        max_tokens: int,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        client = _get_proxy_client()
        underlying = DIRECT_MODEL_MAP.get(self.model_alias, self.model_alias)
        kwargs = self._build_kwargs(
            model=self.model_alias,
            underlying_model=underlying,
            user_message=user_message,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            json_mode=json_mode,
            is_direct=False,
        )
        try:
            resp = client.chat.completions.create(**kwargs)
            COST_TRACKER.record(
                self.name,
                self.model_alias,
                getattr(resp, "model", "") or underlying,
                _extract_usage(resp),
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            logger.error("[%s] proxy call failed: %s", self.name, exc)
            return f"ERROR: {exc}"

    def _call_direct(
        self,
        user_message: str,
        temperature: float,
        max_tokens: int,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        """
        Modo directo (sin Docker/proxy) usando el SDK oficial de OpenAI con
        `max_completion_tokens` y cadena nativa de fallbacks (`DIRECT_FALLBACK_MAP`).
        """
        client = _get_direct_client()
        primary = DIRECT_MODEL_MAP.get(self.model_alias, self.model_alias)
        fallback = DIRECT_FALLBACK_MAP.get(self.model_alias)
        candidates = [primary] + ([fallback] if fallback and fallback != primary else [])

        last_exc: Optional[Exception] = None
        for idx, model_id in enumerate(candidates):
            kwargs = self._build_kwargs(
                model=model_id,
                underlying_model=model_id,
                user_message=user_message,
                temperature=temperature,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                json_mode=json_mode,
                is_direct=True,
            )
            try:
                resp = client.chat.completions.create(**kwargs)
                COST_TRACKER.record(
                    self.name,
                    self.model_alias,
                    getattr(resp, "model", "") or model_id,
                    _extract_usage(resp),
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                if idx == 0 and len(candidates) > 1:
                    logger.warning(
                        "[%s] direct primary %s failed (%s); trying fallback %s",
                        self.name, model_id, exc, candidates[1],
                    )
                else:
                    logger.error("[%s] direct call %s failed: %s", self.name, model_id, exc)
        return f"ERROR: {last_exc}"

    # ------------------------------------------------------------------
    def call_with_json_output(
        self,
        user_message: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
    ) -> dict:
        """
        Llama al LLM con `response_format={"type": "json_object"}`.
        Mantiene el extractor regex como red de seguridad si el backend devuelve texto extra.
        """
        raw = self.call(
            user_message,
            temperature=0.1,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            json_mode=True,
        )

        if raw.startswith("ERROR:"):
            logger.error("[%s] underlying call failed: %s", self.name, raw)
            return {"_error": raw}

        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
        candidate = match.group(1) if match else raw

        if not candidate.lstrip().startswith("{"):
            brace = re.search(r"\{[\s\S]*\}", candidate)
            if brace:
                candidate = brace.group(0)

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            logger.error("[%s] invalid JSON: %s | raw[:300]=%r", self.name, exc, raw[:300])
            return {"_error": f"invalid_json: {exc}", "_raw": raw[:500]}

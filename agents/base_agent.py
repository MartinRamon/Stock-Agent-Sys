"""
Cliente LLM unificado, configurable v\u00eda proxy o directo.

DECISIONES IMPORTANTES:
1. Si LITELLM_USE_PROXY=true, llamamos al proxy via OpenAI SDK (estandar
   de la industria: OpenAI-compat). Modelo = alias del proxy (fast-agent...).
2. Si LITELLM_USE_PROXY=false, llamamos directo via litellm.completion()
   con el modelo provider/model literal (anthropic/claude-opus-4-7).
3. Opus 4.7 RECHAZA temperature/top_p/top_k personalizados. Los omitimos
   automaticamente si el modelo objetivo es Opus 4.7+.

PATRON SINGLETON: los agentes se instancian UNA vez por proceso para
reutilizar conexiones HTTP y evitar reconfigurar litellm en cada llamada.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)

LITELLM_USE_PROXY = os.getenv("LITELLM_USE_PROXY", "true").lower() == "true"
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-1234")

# Mapping alias proxy -> modelo provider/model literal (para modo "directo")
DIRECT_MODEL_MAP = {
    "fast-agent":      "openai/gpt-4o-mini",
    "mid-agent":       "anthropic/claude-sonnet-4-6",
    "synthesis-agent": "anthropic/claude-opus-4-8",
    "critic-agent":    "openai/gpt-5.5",
}

# Modelos que rechazan (o degradan con) parametros de sampling personalizados.
# Los tres frontier de 2026 exigen temperature=default: Opus 4.7+ y gpt-5.5 la
# RECHAZAN (400); Gemini 3.x FALLA/entra en bucle con temperature<1.0. Sin esto,
# fast-agent (Gemini) y critic-agent (gpt-5.5) caian SIEMPRE al fallback (gpt-4o
# -mini / gpt-4o) -- el pipeline funcionaba pero NO usaba los modelos elegidos.
NO_SAMPLING_MODELS = (
    "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6",
    "gemini-3.5-flash", "gemini-3",
    "gpt-5.5", "gpt-5",
)


def _model_blocks_sampling(model_id: str) -> bool:
    return any(name in model_id for name in NO_SAMPLING_MODELS)


# Cliente OpenAI singleton (apuntando al proxy LiteLLM)
_proxy_client: Optional[OpenAI] = None
_client_lock = threading.Lock()


def _get_proxy_client() -> OpenAI:
    global _proxy_client
    with _client_lock:
        if _proxy_client is None:
            _proxy_client = OpenAI(
                base_url=LITELLM_BASE_URL,
                api_key=LITELLM_MASTER_KEY,
                timeout=180.0,
                max_retries=2,
            )
        return _proxy_client


class BaseAgent:
    """
    Clase base. Las subclases configuran name, model_alias y system_prompt.
    `model_alias` debe coincidir con un model_name del litellm_config.yaml
    si se usa proxy, o con una clave de DIRECT_MODEL_MAP si no.
    """

    def __init__(
        self,
        name: str,
        model_alias: str,
        system_prompt: str,
        cache_system: bool = False,
    ):
        self.name = name
        self.model_alias = model_alias
        self.system_prompt = system_prompt
        # cache_system: marca el system prompt con cache_control para el prompt
        # caching de Anthropic (system prompts grandes y fijos -> ~90% menos coste
        # en esos tokens al repetirse). Solo tiene efecto en modelos Anthropic;
        # OpenAI cachea prefijos automaticamente y en gpt-4o-mini es innecesario.
        self.cache_system = cache_system

    # ------------------------------------------------------------------
    def call(
        self,
        user_message: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
    ) -> str:
        if LITELLM_USE_PROXY:
            return self._call_proxy(user_message, temperature, max_tokens, system_prompt)
        return self._call_direct(user_message, temperature, max_tokens, system_prompt)

    def _call_proxy(
        self,
        user_message: str,
        temperature: float,
        max_tokens: int,
        system_prompt: Optional[str] = None,
    ) -> str:
        client = _get_proxy_client()
        sys_text = system_prompt or self.system_prompt
        # Prompt caching de Anthropic: el system prompt viaja como content-block
        # con cache_control. LiteLLM lo traduce a la cache efimera de Anthropic;
        # para OpenAI lo ignora (cachea prefijos por su cuenta). Solo lo activamos
        # en los agentes Anthropic caros (Sonnet fundamental x23, Opus sintesis).
        if self.cache_system:
            system_content = [
                {"type": "text", "text": sys_text,
                 "cache_control": {"type": "ephemeral"}}
            ]
        else:
            system_content = sys_text
        kwargs: dict = {
            "model": self.model_alias,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": max_tokens,
        }
        # Solo pasamos temperature si el modelo SUBYACENTE la soporta. El alias
        # del proxy ("synthesis-agent") nunca contiene el nombre del modelo, asi
        # que se resuelve via DIRECT_MODEL_MAP; sin esto dependiamos de que el
        # drop_params del proxy conociera a Opus 4.8 (no verificado) y un 400
        # habria degradado la sintesis al fallback (gpt-4o) EN SILENCIO.
        underlying = DIRECT_MODEL_MAP.get(self.model_alias, self.model_alias)
        if not _model_blocks_sampling(underlying):
            kwargs["temperature"] = temperature

        try:
            resp = client.chat.completions.create(**kwargs)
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
    ) -> str:
        """Modo directo (sin proxy) usando litellm.completion."""
        # Import perezoso para no requerir litellm si solo se usa proxy
        from litellm import completion

        model_id = DIRECT_MODEL_MAP.get(self.model_alias, self.model_alias)
        kwargs: dict = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt or self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": max_tokens,
            "num_retries": 2,
            "request_timeout": 180,
        }
        if not _model_blocks_sampling(model_id):
            kwargs["temperature"] = temperature

        try:
            resp = completion(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception as exc:
            logger.error("[%s] direct call failed: %s", self.name, exc)
            return f"ERROR: {exc}"

    # ------------------------------------------------------------------
    def call_with_json_output(
        self,
        user_message: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
    ) -> dict:
        """
        Llama al LLM esperando JSON. El system_prompt DEBE instruir a devolver
        JSON. Extrae el JSON aunque venga envuelto en bloques ```json ... ```.
        """
        raw = self.call(
            user_message,
            temperature=0.1,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )

        if raw.startswith("ERROR:"):
            logger.error("[%s] underlying call failed: %s", self.name, raw)
            return {"_error": raw}

        # 1. Probar bloque ```json ... ```
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
        candidate = match.group(1) if match else raw

        # 2. Buscar el primer { ... } si la respuesta tiene texto antes/despues
        if not candidate.lstrip().startswith("{"):
            brace = re.search(r"\{[\s\S]*\}", candidate)
            if brace:
                candidate = brace.group(0)

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            logger.error("[%s] invalid JSON: %s | raw[:300]=%r", self.name, exc, raw[:300])
            return {"_error": f"invalid_json: {exc}", "_raw": raw[:500]}

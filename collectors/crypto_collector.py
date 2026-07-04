"""
Collector de criptomonedas via CoinGecko.

Mejoras respecto al prompt original:
- Rate limiter global (CoinGecko free tier = ~10-30 req/min).
  Limitamos a 8 req/min para tener margen.
- Reintentos con backoff exponencial.
- Devuelve estructuras json-serializables.
- Cabecera User-Agent (CoinGecko marca como abusivos los user agents vacios).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

COINGECKO_BASE = "https://api.coingecko.com/api/v3"

_HEADERS = {
    "User-Agent": "stock-agent-system/1.0 (https://github.com/local/multi-agent-finance)",
    "Accept": "application/json",
}


class _RateLimiter:
    """Rate limiter token-bucket simple, thread-safe."""

    def __init__(self, calls_per_minute: int = 8):
        self._min_interval = 60.0 / max(calls_per_minute, 1)
        self._last_call = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()


_LIMITER = _RateLimiter(calls_per_minute=8)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(requests.RequestException),
    reraise=False,
)
def _get(url: str, params: Optional[dict] = None, timeout: int = 15) -> Optional[dict | list]:
    _LIMITER.acquire()
    resp = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
    if resp.status_code == 429:
        # Rate limit explicito: respeta Retry-After si viene
        wait_s = int(resp.headers.get("Retry-After", "30"))
        logger.warning("CoinGecko 429, sleeping %ds", wait_s)
        time.sleep(wait_s)
        resp.raise_for_status()
    resp.raise_for_status()
    return resp.json()


def fetch_crypto_data(coins: list[str]) -> list[dict]:
    """Datos de mercado para una lista de criptos."""
    if not coins:
        return []
    try:
        data = _get(
            f"{COINGECKO_BASE}/coins/markets",
            params={
                "vs_currency": "usd",
                "ids": ",".join(coins),
                "order": "market_cap_desc",
                "sparkline": True,
                "price_change_percentage": "1h,24h,7d,30d",
            },
        )
    except Exception as exc:
        logger.error("CoinGecko markets error: %s", exc)
        return []

    if not isinstance(data, list):
        logger.error("Unexpected CoinGecko response shape: %r", type(data))
        return []

    enriched: list[dict] = []
    for coin in data:
        try:
            ath = coin.get("ath")
            price = coin.get("current_price")
            coin["ath_distance_pct"] = (
                round(((price / ath) - 1) * 100, 2) if ath and price else None
            )
            enriched.append(coin)
        except Exception:
            enriched.append(coin)

    logger.info("Fetched %d crypto assets", len(enriched))
    return enriched


def fetch_crypto_ohlcv(coin_id: str, days: int = 90) -> list[list]:
    """
    OHLC historico via /coins/{id}/ohlc.

    Nota: el endpoint /ohlc NO devuelve volumen. Para tener Volume utilizable
    en indicadores tecnicos (volume_z_score, OBV, VWAP) usar
    `fetch_crypto_market_chart` que devuelve [timestamp, price, volume] y se
    agrega a OHLCV diario en `crypto_ohlcv_to_dataframe`.

    Mantiene compatibilidad con codigo legacy.
    """
    try:
        data = _get(
            f"{COINGECKO_BASE}/coins/{coin_id}/ohlc",
            params={"vs_currency": "usd", "days": days},
        )
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.error("CoinGecko OHLC error for %s: %s", coin_id, exc)
        return []


def fetch_crypto_market_chart(coin_id: str, days: int = 90) -> dict:
    """
    Devuelve datos historicos CON VOLUMEN via /coins/{id}/market_chart.

    Estructura:
      {
        "prices":        [[timestamp_ms, price_usd], ...],
        "market_caps":   [[timestamp_ms, mcap], ...],
        "total_volumes": [[timestamp_ms, volume_usd], ...],
      }

    Granularidad (auto, segun `days`, SIN pasar 'interval'):
      - 1      -> 5 min
      - 2-90   -> hourly
      - 91+    -> daily
    El caller agrega a diario en `crypto_ohlcv_to_dataframe` (resample 'D').

    NO se pasa 'interval=daily': ese parametro es EXCLUSIVO de los planes de
    pago (Analyst/Lite/Pro/Enterprise). En el plan publico/Demo gratuito
    CoinGecko RECHAZA la request (error) -> _get reintenta y devuelve {},
    dejando a crypto SIN volumen (sin OBV/VWAP/volume_z_score). Confiamos en
    la auto-granularidad: con days=90 devuelve horario y se agrega a diario.
    """
    try:
        data = _get(
            f"{COINGECKO_BASE}/coins/{coin_id}/market_chart",
            params={"vs_currency": "usd", "days": days},
        )
        if not isinstance(data, dict):
            return {}
        return data
    except Exception as exc:
        logger.error("CoinGecko market_chart error for %s: %s", coin_id, exc)
        return {}

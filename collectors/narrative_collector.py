"""
Collector de rotacion de narrativa/sector (B1) via CoinGecko /coins/categories.

CONTEXTO (junio 2026): el mercado es un bull run SELECTIVO -- BTC lidera la
estructura y las alts rotan en rallies cortos impulsados por NARRATIVA. Saber
que sector lidera hoy (AI, RWA, DePIN, memes, L2...) es senal de timing pura.

Coste: $0 (endpoint soportado en el plan Demo gratuito).
Una sola llamada por run; se cachea el resultado por proceso.
"""
from __future__ import annotations

import logging
from typing import Optional

from collectors.crypto_collector import COINGECKO_BASE, _get

logger = logging.getLogger(__name__)

_cache: Optional[dict] = None
_loaded = False


def reset_cache() -> None:
    """
    Invalida la rotacion de narrativas cacheada. El cache es por PROCESO: en
    modo scheduler el run de manana reutilizaria la narrativa de ayer (una
    senal de timing de 24h). El supervisor llama a esto al inicio de cada run.
    """
    global _cache, _loaded
    _cache = None
    _loaded = False


def fetch_category_rotation(top_n: int = 6) -> dict:
    """
    Devuelve las narrativas lideres y rezagadas por cambio de market cap 24h.

    {
      "leading": [{"name": "Artificial Intelligence", "change_24h": 8.3}, ...],
      "lagging": [{"name": "...", "change_24h": -5.1}, ...],
      "summary": "Lideres: AI (+8.3%), RWA (+5.1%) | Rezagados: ...",
    }
    Siempre devuelve un dict (nunca lanza).
    """
    global _cache, _loaded
    if _loaded:
        return _cache or {}
    _loaded = True

    out = {"leading": [], "lagging": [], "summary": ""}
    try:
        data = _get(f"{COINGECKO_BASE}/coins/categories", params={"order": "market_cap_change_24h_desc"})
    except Exception as exc:
        logger.warning("CoinGecko /coins/categories fallo: %s", exc)
        _cache = out
        return out

    if not isinstance(data, list) or not data:
        _cache = out
        return out

    def _row(c: dict) -> Optional[dict]:
        ch = c.get("market_cap_change_24h")
        name = c.get("name")
        if ch is None or not name:
            return None
        return {"name": name, "change_24h": round(float(ch), 2)}

    rows = [r for r in (_row(c) for c in data) if r is not None]
    rows.sort(key=lambda r: r["change_24h"], reverse=True)

    leading = rows[:top_n]
    lagging = rows[-top_n:][::-1] if len(rows) > top_n else []

    lead_str = ", ".join(f"{r['name']} ({r['change_24h']:+.1f}%)" for r in leading)
    lag_str = ", ".join(f"{r['name']} ({r['change_24h']:+.1f}%)" for r in lagging)
    summary = f"Narrativas lideres: {lead_str}"
    if lag_str:
        summary += f" | Rezagadas: {lag_str}"

    out = {"leading": leading, "lagging": lagging, "summary": summary}
    _cache = out
    logger.info("Narrativa: %s", summary[:160])
    return out

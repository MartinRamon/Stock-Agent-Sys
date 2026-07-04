"""
Collector de derivados (A2): funding rate + open interest via ccxt.

POR QUE IMPORTA (scout crypto):
  - funding_rate muy positivo  = longs masificados pagando para mantener la
    posicion -> mercado recalentado, riesgo de long-squeeze (bajista corto plazo).
  - funding_rate negativo       = shorts masificados pagando -> setup de
    short-squeeze (la asimetria alcista mas limpia del small-cap crypto).
  - open_interest creciente con precio subiendo = nuevo dinero (confirmacion);
    OI alto con funding extremo = posicionamiento fragil.

DISENO:
  - ccxt es OPCIONAL: si no esta instalado, todo degrada a {"perp_available": False}
    y el pipeline sigue sin derivados (nunca rompe un nodo).
  - 1 sola llamada batch `fetch_funding_rates()` cubre TODOS los perps USDT; se
    cachea por proceso (el pipeline corre 1 vez/dia).
  - Open interest se pide por simbolo (best-effort); si falla, funding sigue.
  - Un Lock serializa las llamadas: el fan-out de LangGraph usa hasta 8 hilos y
    el objeto exchange de ccxt no es thread-safe.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_exchange = None                      # instancia ccxt cacheada
_funding_map: Optional[dict] = None   # {base_symbol_upper: funding_info}
_funding_loaded = False               # ya intentamos cargar (aunque falle)

# Umbrales de funding ANUALIZADO (%) para clasificar el posicionamiento.
_CROWDED_LONG_APR = 30.0    # > +30%/anual pagando longs = recalentado
_CROWDED_SHORT_APR = -10.0  # < -10%/anual pagando shorts = squeeze setup


def reset_cache() -> None:
    """
    Invalida el funding map cacheado. El cache es por PROCESO: en modo
    scheduler (proceso vivo durante dias) el run de manana reutilizaria el
    funding/OI de ayer como si fuera fresco. El supervisor llama a esto al
    inicio de cada pipeline run.
    """
    global _funding_map, _funding_loaded
    with _LOCK:
        _funding_map = None
        _funding_loaded = False


def _get_exchange():
    """Devuelve una instancia de Binance (perp USDT) o None si ccxt falta."""
    global _exchange
    if _exchange is not None:
        return _exchange
    try:
        import ccxt  # import perezoso: dependencia opcional
    except ImportError:
        logger.info("ccxt no instalado; derivados desactivados (funding/OI)")
        return None
    try:
        _exchange = ccxt.binance({
            "enableRateLimit": True,
            "options": {"defaultType": "swap"},  # mercados de futuros perpetuos
        })
        return _exchange
    except Exception as exc:
        logger.warning("No se pudo inicializar ccxt binance: %s", exc)
        return None


def _load_funding_map() -> dict:
    """Carga (una vez) el mapa base_symbol -> funding info de todos los perps."""
    global _funding_map, _funding_loaded
    if _funding_loaded:
        return _funding_map or {}
    _funding_loaded = True

    ex = _get_exchange()
    if ex is None:
        _funding_map = {}
        return _funding_map

    try:
        rates = ex.fetch_funding_rates()  # 1 call: todos los perps USDT
    except Exception as exc:
        logger.warning("fetch_funding_rates fallo: %s", exc)
        _funding_map = {}
        return _funding_map

    mapping: dict = {}
    for symbol, info in (rates or {}).items():
        # symbol ej. "SOL/USDT:USDT" -> base "SOL"; solo perps margenados en USDT
        if "/USDT" not in symbol:
            continue
        base = symbol.split("/")[0].upper()
        mapping.setdefault(base, info)
    _funding_map = mapping
    logger.info("Funding map cargado: %d perps USDT", len(mapping))
    return _funding_map


def _classify(funding_apr: Optional[float]) -> str:
    if funding_apr is None:
        return "unknown"
    if funding_apr > _CROWDED_LONG_APR:
        return "crowded_long"      # recalentado, riesgo de long-squeeze
    if funding_apr < _CROWDED_SHORT_APR:
        return "crowded_short"     # setup de short-squeeze (asimetria alcista)
    return "neutral"


def fetch_funding_oi(base_symbol: str) -> dict:
    """
    Funding rate + open interest del perp USDT de `base_symbol` (ej. "SOL").

    Devuelve siempre un dict (nunca lanza). Si no hay perp o ccxt falta,
    perp_available=False y el resto de campos van a None.
    """
    base = (base_symbol or "").upper()
    out = {
        "perp_available": False,
        "funding_rate": None,                  # fraccion por intervalo (~8h)
        "funding_rate_annualized_pct": None,
        "open_interest_usd": None,
        "positioning_signal": "unknown",       # crowded_long|crowded_short|neutral
        "exchange": "binance",
    }
    if not base:
        return out

    with _LOCK:
        fmap = _load_funding_map()
        info = fmap.get(base)
        if not info:
            return out

        rate = info.get("fundingRate")
        try:
            rate = float(rate) if rate is not None else None
        except (TypeError, ValueError):
            rate = None

        apr = None
        if rate is not None:
            # Binance liquida funding cada 8h => 3 veces/dia.
            apr = round(rate * 3 * 365 * 100, 2)

        out["perp_available"] = True
        out["funding_rate"] = rate
        out["funding_rate_annualized_pct"] = apr
        out["positioning_signal"] = _classify(apr)

        # Open interest (best-effort, por simbolo)
        ex = _get_exchange()
        symbol = info.get("symbol") or f"{base}/USDT:USDT"
        if ex is not None:
            try:
                oi = ex.fetch_open_interest(symbol)
                oi_usd = oi.get("openInterestValue")
                if oi_usd is None:
                    # fallback: amount * mark price si esta disponible
                    amt = oi.get("openInterestAmount")
                    mark = (oi.get("info") or {}).get("markPrice")
                    if amt is not None and mark is not None:
                        oi_usd = float(amt) * float(mark)
                out["open_interest_usd"] = round(float(oi_usd), 2) if oi_usd is not None else None
            except Exception as exc:
                logger.debug("fetch_open_interest %s fallo: %s", symbol, exc)

    return out

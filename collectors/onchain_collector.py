"""
Collector on-chain (A5) via DefiLlama -- 100% gratis, sin API key.

Proporciona el "fundamental" real de crypto que reemplaza la constante 5:
  - TVL (Total Value Locked) y su momentum 7d  -> uso real del protocolo.
  - mcap/TVL ratio                              -> valoracion vs uso.

NOTA SOBRE UNLOCKS (A3): el calendario preciso de unlocks/vesting de DefiLlama
(/emissions) es PRO-ONLY ($300/mo, verificado: devuelve HTTP 402). En su lugar
el scorer usa un PROXY gratuito de presion de dilucion: el ratio de supply
circulante/total de CoinGecko (ver analysis/crypto_fundamentals.py). Si algun
dia se contrata un feed de unlocks, se enchufa ahi sin tocar el resto.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_DEFILLAMA_PROTOCOLS = "https://api.llama.fi/protocols"
_HEADERS = {"User-Agent": "stock-agent-system/1.0", "Accept": "application/json"}

_LOCK = threading.Lock()
_gecko_map: Optional[dict] = None   # {gecko_id: {tvl, change_7d, mcap, category, name}}
_loaded = False                     # ya intentamos cargar (aunque falle)


def reset_cache() -> None:
    """
    Invalida el mapa de protocolos cacheado. El cache es por PROCESO: en modo
    scheduler el run de manana reutilizaria el TVL (y su cambio 7d) de ayer.
    El supervisor llama a esto al inicio de cada pipeline run.
    """
    global _gecko_map, _loaded
    with _LOCK:
        _gecko_map = None
        _loaded = False


def _load_protocol_map() -> dict:
    """
    Descarga /protocols una vez y construye {gecko_id -> fila resumida}.
    Si un gecko_id mapea a varios protocolos, conserva el de mayor TVL.
    """
    global _gecko_map, _loaded
    if _loaded:
        return _gecko_map or {}
    _loaded = True

    try:
        resp = requests.get(_DEFILLAMA_PROTOCOLS, headers=_HEADERS, timeout=25)
        resp.raise_for_status()
        rows = resp.json()
    except Exception as exc:
        logger.warning("DefiLlama /protocols fallo: %s", exc)
        _gecko_map = {}
        return _gecko_map

    if not isinstance(rows, list):
        _gecko_map = {}
        return _gecko_map

    mapping: dict = {}
    for r in rows:
        gid = r.get("gecko_id")
        if not gid:
            continue
        tvl = r.get("tvl")
        if tvl is None:
            continue
        prev = mapping.get(gid)
        if prev is not None and (prev.get("tvl") or 0) >= tvl:
            continue  # ya tenemos uno con mas TVL para este gecko_id
        mapping[gid] = {
            "name": r.get("name"),
            "tvl": tvl,
            "change_7d": r.get("change_7d"),     # % cambio TVL 7d
            "change_1d": r.get("change_1d"),
            "mcap": r.get("mcap"),
            "category": r.get("category"),
        }
    _gecko_map = mapping
    logger.info("DefiLlama: %d protocolos con gecko_id+TVL cargados", len(mapping))
    return _gecko_map


def fetch_tvl_signal(gecko_id: str) -> dict:
    """
    Senal de TVL para un coin (por su id de CoinGecko = gecko_id de DefiLlama).

    Devuelve siempre un dict (nunca lanza). has_tvl=False si el coin no es un
    protocolo DeFi con TVL (ej. L1 puro, meme, exchange token).
    """
    out = {
        "has_tvl": False,
        "tvl_usd": None,
        "tvl_change_7d_pct": None,
        "mcap_tvl_ratio": None,
        "category": None,
        "source": "defillama",
    }
    if not gecko_id:
        return out

    with _LOCK:
        gmap = _load_protocol_map()
    row = gmap.get(gecko_id)
    if not row:
        return out

    tvl = row.get("tvl")
    mcap = row.get("mcap")
    out["has_tvl"] = True
    out["tvl_usd"] = round(float(tvl), 2) if tvl is not None else None
    out["tvl_change_7d_pct"] = (
        round(float(row["change_7d"]), 2) if row.get("change_7d") is not None else None
    )
    out["category"] = row.get("category")
    if mcap and tvl and tvl > 0:
        out["mcap_tvl_ratio"] = round(float(mcap) / float(tvl), 2)
    return out

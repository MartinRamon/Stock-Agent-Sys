"""
Constructor de universo DINAMICO (fix del Fallo 1: universo estatico que solo
encoge — los ganadores cruzan el techo de $5B y nadie los reemplaza).

Estrategia "ampliar con cautela" (roadmap A1/A2):
  - La lista curada de config/universe.yaml SIEMPRE entra (guardarrail).
  - A1 · EDGAR company_tickers.json: poblacion small-cap real, gratuita y
    autoritativa. Como el fichero NO viene ordenado por tamano, tomar los
    primeros N gastaria las llamadas en mega-caps; en su lugar se MUESTREA
    aleatoriamente -> cobertura rotatoria que, run tras run, recorre toda la
    poblacion. Se activa solo si hay identidad SEC (sin ella el comportamiento
    es identico al de hoy: universo estatico).
  - A2 · finvizfinance: small-caps liquidas YA pre-filtradas. Opt-in (la lib no
    es dependencia dura); best-effort, degrada a EDGAR/estatico.

Los filtros duros del screener (min_avg_volume, min_price, rango de market_cap)
hacen de guardarrail anti-basura sobre cualquier nombre descubierto.
"""
from __future__ import annotations

import logging
import random
from typing import Optional

logger = logging.getLogger(__name__)


def _clean_tickers(tickers) -> list[str]:
    """
    Normaliza y filtra ruido obvio (warrants/units/preferentes: sufijos -WT,
    .U, /WS, etc.). Mantiene solo simbolos alfabeticos de hasta 5 caracteres.
    """
    out: list[str] = []
    seen: set[str] = set()
    for t in tickers:
        s = str(t).strip().upper()
        if not s or len(s) > 5 or not s.isalpha():
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _edgar_universe(max_tickers: int) -> list[str]:
    """
    Muestra aleatoria de la poblacion EDGAR. [] si no hay identidad/red.

    La semilla es la FECHA del dia: el universo es reproducible dentro del
    mismo dia (dos runs identicos ven los mismos tickers -- clave para
    depurar y comparar) y rota diariamente, que era el objetivo original
    de la cobertura rotatoria.
    """
    try:
        from datetime import date

        from collectors.sec_collector import _ticker_cik_map, sec_available
        if not sec_available():
            return []
        all_tickers = _clean_tickers(_ticker_cik_map().keys())
        if not all_tickers:
            return []
        if max_tickers > 0 and len(all_tickers) > max_tickers:
            rng = random.Random(date.today().isoformat())
            return rng.sample(all_tickers, max_tickers)
        return all_tickers
    except Exception as exc:
        logger.warning("EDGAR universe build failed: %s", exc)
        return []


def _finviz_universe(cfg: dict) -> list[str]:
    """
    Small-caps liquidas via finvizfinance (best-effort, opt-in). Reusa los
    filtros del screener como guardarrail. [] si la lib no esta o falla.
    """
    try:
        from finvizfinance.screener.overview import Overview
    except Exception:
        logger.info("finvizfinance no instalado; se omite el carril A2")
        return []
    try:
        filters = cfg.get("filters") or {
            "Market Cap.": "Small (under $2bln)",
            "Average Volume": "Over 500K",
            "Price": "Over $2",
        }
        fo = Overview()
        fo.set_filter(filters_dict=filters)
        df = fo.screener_view()
        if df is None or "Ticker" not in getattr(df, "columns", []):
            return []
        return _clean_tickers(df["Ticker"].tolist())
    except Exception as exc:
        logger.warning("finviz universe build failed: %s", exc)
        return []


def build_stock_universe(static_universe: list[str], stock_cfg: dict) -> list[str]:
    """
    Universo final = curado estatico  UNION  EDGAR(muestra)  UNION  finviz.
    Siempre incluye el estatico (guardarrail). Degrada a estatico si las
    fuentes dinamicas no estan disponibles.
    """
    uni_cfg = stock_cfg.get("universe", {}) or {}
    tickers: list[str] = list(static_universe or [])

    edgar_cfg = uni_cfg.get("edgar", {}) or {}
    if edgar_cfg.get("enabled", True):
        added = _edgar_universe(int(edgar_cfg.get("max_tickers", 1000)))
        tickers.extend(added)
        logger.info("Universe: +%d tickers from EDGAR (random sample)", len(added))

    finviz_cfg = uni_cfg.get("finviz", {}) or {}
    if finviz_cfg.get("enabled", False):
        added = _finviz_universe(finviz_cfg)
        tickers.extend(added)
        logger.info("Universe: +%d tickers from finviz", len(added))

    # Dedup preservando orden (estatico primero), normalizando a mayusculas.
    seen: set[str] = set()
    final: list[str] = []
    for t in tickers:
        s = str(t).strip().upper()
        if s and s not in seen:
            seen.add(s)
            final.append(s)
    logger.info("Universe: %d tickers total (static=%d)", len(final), len(static_universe or []))
    return final

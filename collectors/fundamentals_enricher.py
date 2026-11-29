"""
Enriquecimiento de fundamentales con fuentes oficiales (A: datos small-cap).

Centraliza la POLITICA de merge sobre el dict `stocks` que produce
stock_collector.fetch_stock_data:

  - FINRA short interest  -> AUTORITATIVO: pisa short_ratio/shares_short de
    yfinance (suelen ir desfasados en small-caps) y recalcula short_pct_float
    con shares_outstanding. Anyade short_interest_change_pct (senal nueva).
  - SEC companyfacts      -> GAP-FILL: solo rellena revenue_growth /
    profit_margin / current_ratio cuando yfinance los dejo en None.
  - SEC Form 4 insiders   -> AUTORITATIVO con fallback: prefiere Form 4; si no
    hay identidad SEC o falla, cae a yfinance insider_transactions.

Todo es best-effort: cualquier fallo por ticker se traga y se sigue.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from collectors.finra_collector import fetch_short_interest
from collectors.sec_collector import (
    fetch_sec_fundamentals,
    fetch_sec_insider,
    fetch_sec_recent_filings,
    sec_available,
)
from collectors.stock_collector import fetch_insider_transactions

logger = logging.getLogger(__name__)

_GAPFILL_KEYS = ("revenue_growth", "profit_margin", "current_ratio")


def _merge_finra(fund: dict, si: dict) -> None:
    if si.get("short_ratio") is not None:
        fund["short_ratio"] = si["short_ratio"]
    if si.get("shares_short") is not None:
        fund["shares_short"] = si["shares_short"]
        shares_out = fund.get("shares_outstanding")
        if shares_out:
            fund["short_pct_float"] = round(si["shares_short"] / shares_out, 4)
    if si.get("change_pct") is not None:
        fund["short_interest_change_pct"] = si["change_pct"]
    fund["short_interest_date"] = si.get("settlement_date")
    fund["short_interest_source"] = "finra"


def _merge_sec_fundamentals(fund: dict, sf: dict) -> None:
    filled = []
    for k in _GAPFILL_KEYS:
        if fund.get(k) is None and sf.get(k) is not None:
            fund[k] = sf[k]
            filled.append(k)
    if filled:
        fund["sec_gapfilled"] = filled


def enrich_fundamentals(
    stocks: dict,
    *,
    insider_tickers: list[str],
    insider_lookback_days: int = 90,
    max_workers: int = 4,
) -> dict:
    """
    Muta `stocks` in place. `insider_tickers` es la subset prioritaria (con
    catalyst) para la que merece la pena el coste de parsear Form 4.
    Devuelve un pequenyo dict de stats para logging.
    """
    finalists = [t for t, d in stocks.items() if isinstance(d.get("fundamentals"), dict)]
    if not finalists:
        return {"finra": 0, "sec_fund": 0, "insider": 0}
    sec_ok = sec_available()
    stats = {"finra": 0, "sec_fund": 0, "insider": 0}

    def _enrich_one(ticker: str) -> tuple[str, bool, bool]:
        fund = stocks[ticker]["fundamentals"]
        got_finra = fund.get("short_interest_source") == "finra"
        got_sec = False
        if not got_finra:
            try:
                si = fetch_short_interest(ticker)
                if si:
                    _merge_finra(fund, si)
                    got_finra = True
            except Exception as exc:
                logger.debug("FINRA enrich %s: %s", ticker, exc)
        if sec_ok:
            try:
                sf = fetch_sec_fundamentals(ticker)
                if sf:
                    _merge_sec_fundamentals(fund, sf)
                    got_sec = True
            except Exception as exc:
                logger.debug("SEC fundamentals enrich %s: %s", ticker, exc)
            # R4: filings 8-K recientes y riesgo de dilucion S-3 / 424B5
            try:
                filings = fetch_sec_recent_filings(ticker)
                if filings:
                    fund["sec_filings"] = filings
            except Exception as exc:
                logger.debug("SEC filings enrich %s: %s", ticker, exc)
        return ticker, got_finra, got_sec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for _, got_finra, got_sec in pool.map(_enrich_one, finalists):
            stats["finra"] += int(got_finra)
            stats["sec_fund"] += int(got_sec)

    # Insiders: subset prioritaria (catalysts + rescatados por carriles).
    # Si ya vino precargado del carril insider_cluster, no repetimos la descarga.
    for ticker in insider_tickers:
        if ticker not in stocks:
            continue
        existing = (stocks[ticker].get("fundamentals") or {}).get("insider_transactions")
        if isinstance(existing, dict) and (existing.get("n_buys", 0) + existing.get("n_sells", 0) > 0):
            stats["insider"] += 1
            continue
        ins = None
        if sec_ok:
            ins = fetch_sec_insider(ticker, lookback_days=insider_lookback_days)
        if ins is None:
            ins = fetch_insider_transactions(ticker, lookback_days=insider_lookback_days)
        if ins and (ins["n_buys"] + ins["n_sells"] > 0):
            stocks[ticker].setdefault("fundamentals", {})["insider_transactions"] = ins
            stats["insider"] += 1

    logger.info(
        "[ENRICH] FINRA short-interest: %d | SEC gap-fill: %d | insiders: %d | SEC identity: %s",
        stats["finra"], stats["sec_fund"], stats["insider"], "yes" if sec_ok else "no",
    )
    return stats

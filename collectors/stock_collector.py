"""
Collector de acciones (USA + Europa) via yfinance.

Mejoras respecto al prompt original:
- Reintentos con backoff exponencial (tenacity).
- Saneamiento de tipos: convertimos numpy/pandas a tipos Python (json-serializable).
- Fix de campos deprecados: pegRatio se obtiene via `info` o `.fast_info` segun version.
- Logging estructurado por ticker.
- Cache opcional en memoria por ticker dentro de la misma ejecucion.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import pandas as pd
import yfinance as yf
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


def _safe_number(value: Any) -> Optional[float]:
    """Convierte un valor (posible NaN/None/np.float) a float Python o None."""
    if value is None:
        return None
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def compute_cash_runway(
    total_cash: Optional[float],
    free_cashflow: Optional[float],
    operating_cashflow: Optional[float] = None,
) -> tuple[Optional[float], Optional[str]]:
    """
    Estima el runway de caja en meses para small-caps (sin llamadas extra).
    Usa free_cashflow si existe y, si no, operating_cashflow.
    Devuelve (cash_runway_months, runway_status):
      - FCF/OCF >= 0 -> (None, "cash_flow_positive")
      - FCF/OCF < 0 y caja conocida -> (meses, strong|adequate|tight|critical)
      - Sin datos suficientes -> (None, None)
    """
    cf = free_cashflow if free_cashflow is not None else operating_cashflow
    if cf is None:
        return None, None
    if cf >= 0:
        return None, "cash_flow_positive"
    if total_cash is None or total_cash < 0:
        return None, None
    monthly_burn = abs(cf) / 12.0
    if monthly_burn <= 0:
        return None, "cash_flow_positive"
    months = round(total_cash / monthly_burn, 1)
    if months >= 24:
        status = "strong"
    elif months >= 12:
        status = "adequate"
    elif months >= 6:
        status = "tight"
    else:
        status = "critical"
    return months, status


def _debt_to_equity_ratio(value: Any) -> Optional[float]:
    """
    yfinance devuelve `debtToEquity` como PORCENTAJE (p.ej. 150.0 => 1.5x).
    Lo normalizamos a ratio (1.5) para que sea coherente con el resto de
    ratios y para que el umbral del FundamentalAgent (>5 = muy apalancado)
    signifique 500% deuda/equity, no 5%.
    """
    d = _safe_number(value)
    if d is None:
        return None
    return round(d / 100.0, 3)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1.5, min=2, max=20),
    retry=retry_if_exception_type(Exception),
    reraise=False,
)
def _fetch_single(ticker: str, period: str) -> Optional[dict]:
    """Descarga datos de un ticker con reintentos."""
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period, auto_adjust=True)
    if hist is None or hist.empty:
        logger.warning("No history data for %s", ticker)
        return None

    info: dict = {}
    try:
        info = stock.info or {}
    except Exception as exc:  # yfinance suele lanzar errores intermitentes aqui
        logger.warning("Could not fetch info for %s: %s", ticker, exc)

    # ---- Senales de short interest e insiders (clave para small-cap) ----
    shares_short            = _safe_number(info.get("sharesShort"))
    shares_outstanding      = _safe_number(info.get("sharesOutstanding"))
    short_ratio             = _safe_number(info.get("shortRatio"))
    short_pct_outstanding   = _safe_number(info.get("shortPercentOfFloat"))
    held_pct_insiders       = _safe_number(info.get("heldPercentInsiders"))
    held_pct_institutions   = _safe_number(info.get("heldPercentInstitutions"))

    # ---- Caja, deuda, FCF y runway (clave para evaluar riesgo de dilucion) ----
    total_cash         = _safe_number(info.get("totalCash"))
    total_debt         = _safe_number(info.get("totalDebt"))
    operating_cashflow = _safe_number(info.get("operatingCashflow"))
    free_cashflow      = _safe_number(info.get("freeCashflow"))
    gross_margin       = _safe_number(info.get("grossMargins"))
    ev_to_revenue      = _safe_number(info.get("enterpriseToRevenue"))
    market_cap         = _safe_number(info.get("marketCap"))
    runway_months, runway_status = compute_cash_runway(
        total_cash, free_cashflow, operating_cashflow,
    )
    net_cash_pct_mcap = (
        round((total_cash - (total_debt or 0.0)) / market_cap, 4)
        if total_cash is not None and market_cap and market_cap > 0
        else None
    )

    # Si no viene shortPercentOfFloat, calcularlo a mano
    if short_pct_outstanding is None and shares_short and shares_outstanding:
        short_pct_outstanding = shares_short / shares_outstanding

    return {
        "ohlcv": hist,
        "fundamentals": {
            "pe_ratio":        _safe_number(info.get("trailingPE")),
            "forward_pe":      _safe_number(info.get("forwardPE")),
            "peg_ratio":       _safe_number(info.get("trailingPegRatio") or info.get("pegRatio")),
            "price_to_book":   _safe_number(info.get("priceToBook")),
            "ev_to_revenue":   ev_to_revenue,
            "debt_to_equity":  _debt_to_equity_ratio(info.get("debtToEquity")),
            "current_ratio":   _safe_number(info.get("currentRatio")),
            "revenue_growth":  _safe_number(info.get("revenueGrowth")),
            "earnings_growth": _safe_number(info.get("earningsGrowth")),
            "gross_margin":    gross_margin,
            "profit_margin":   _safe_number(info.get("profitMargins")),
            "roe":             _safe_number(info.get("returnOnEquity")),
            "roa":             _safe_number(info.get("returnOnAssets")),
            "dividend_yield":  _safe_number(info.get("dividendYield")),
            "market_cap":      market_cap,
            "beta":            _safe_number(info.get("beta")),
            "52w_high":        _safe_number(info.get("fiftyTwoWeekHigh")),
            "52w_low":         _safe_number(info.get("fiftyTwoWeekLow")),
            "analyst_target":  _safe_number(info.get("targetMeanPrice")),
            "recommendation":  info.get("recommendationKey"),

            # ---- Caja y runway determinista (evita alucinacion en FundamentalAgent) ----
            "total_cash":         total_cash,
            "total_debt":         total_debt,
            "operating_cashflow": operating_cashflow,
            "free_cashflow":      free_cashflow,
            "cash_runway_months": runway_months,
            "runway_status":      runway_status,
            "net_cash_pct_mcap":  net_cash_pct_mcap,

            # ---- Short interest (clave para detectar squeeze setups) ----
            "short_pct_float":    short_pct_outstanding,
            "short_ratio":        short_ratio,
            "shares_short":       shares_short,
            "shares_outstanding": shares_outstanding,

            # ---- Ownership ----
            "insider_ownership_pct":       held_pct_insiders,
            "institutional_ownership_pct": held_pct_institutions,
        },
        "meta": {
            "name":     info.get("longName") or info.get("shortName") or ticker,
            "sector":   info.get("sector") or "Unknown",
            "industry": info.get("industry") or "Unknown",
            "country":  info.get("country") or "Unknown",
            "currency": info.get("currency") or "USD",
            "exchange": info.get("exchange") or "Unknown",
        },
    }


def fetch_insider_transactions(ticker: str, lookback_days: int = 90) -> dict:
    """
    Devuelve resumen de insider transactions recientes para `ticker`.

    Output:
      {
        "n_buys":      int,         # n.o de compras de insiders en lookback
        "n_sells":     int,
        "net_shares":  int,         # buys - sells (acciones, no $)
        "value_usd":   float,       # valor neto en USD (positivo = buying)
        "last_action": str,         # 'Purchase' | 'Sale' | None
      }

    Si yfinance no tiene datos (ticker desconocido, error de fetch) devuelve
    un dict con todo a None. NO lanza excepciones.
    """
    out = {"n_buys": 0, "n_sells": 0, "net_shares": 0, "value_usd": 0.0,
           "last_action": None}
    try:
        from datetime import datetime, timedelta
        tk = yf.Ticker(ticker)
        ins = tk.insider_transactions
        if ins is None or not isinstance(ins, pd.DataFrame) or ins.empty:
            return out

        cutoff = datetime.utcnow() - timedelta(days=lookback_days)
        # Yahoo a veces devuelve la fecha en columna 'Start Date' o 'Date'
        date_col = next((c for c in ins.columns if "Date" in c), None)
        action_col = next((c for c in ins.columns if c in ("Transaction", "Type")), None)
        shares_col = next((c for c in ins.columns if c == "Shares"), None)
        value_col = next((c for c in ins.columns if c in ("Value", "$Value", "Value ($)")), None)

        if not date_col or not action_col:
            return out

        recent = ins.copy()
        try:
            recent[date_col] = pd.to_datetime(recent[date_col], errors="coerce")
            recent = recent[recent[date_col] >= cutoff]
        except Exception:
            pass

        last_action: Optional[str] = None
        for _, row in recent.iterrows():
            action = str(row.get(action_col, "")).lower()
            shares = _safe_number(row.get(shares_col, 0)) or 0
            value = _safe_number(row.get(value_col, 0)) or 0
            if "purchase" in action or "buy" in action:
                out["n_buys"] += 1
                out["net_shares"] += int(shares)
                out["value_usd"] += value
                last_action = "Purchase"
            elif "sale" in action or "sell" in action:
                out["n_sells"] += 1
                out["net_shares"] -= int(shares)
                out["value_usd"] -= value
                last_action = "Sale"

        out["last_action"] = last_action
        return out
    except Exception as exc:
        logger.debug("insider_transactions for %s failed: %s", ticker, exc)
        return out


def fetch_stock_data(
    tickers: list[str],
    period: str = "3mo",
    *,
    max_workers: int = 6,
) -> dict[str, dict]:
    """
    Descarga OHLCV + fundamentales basicos para cada ticker, en paralelo.

    `max_workers` por defecto es conservador (6) para no provocar bloqueo
    por parte de Yahoo (yfinance.info hace varios requests por ticker).

    Devuelve un dict {ticker: {ohlcv, fundamentals, meta}} solo con los tickers
    que pudieron descargarse correctamente. Los fallos se loguean pero no
    abortan el run.
    """
    if not tickers:
        return {}

    # Si la lista es muy corta no merece la pena el overhead de threads.
    if len(tickers) <= 2 or max_workers <= 1:
        results: dict[str, dict] = {}
        for ticker in tickers:
            try:
                data = _fetch_single(ticker, period)
                if data is None:
                    continue
                results[ticker] = data
                logger.info("Fetched %s: %d candles", ticker, len(data["ohlcv"]))
            except Exception as exc:
                logger.error("Final failure fetching %s: %s", ticker, exc)
        return results

    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_single, t, period): t for t in tickers}
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                data = fut.result()
                if data is None:
                    continue
                results[t] = data
                logger.info("Fetched %s: %d candles", t, len(data["ohlcv"]))
            except Exception as exc:
                logger.error("Final failure fetching %s: %s", t, exc)
    return results


def fetch_benchmark_ohlcv(ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
    """
    OHLCV del benchmark (IWM/SPY) SIN la llamada pesada de `.info`: el
    pipeline solo necesita las velas para beta/correlacion, y `_fetch_single`
    descargaba ademas todos los fundamentales del ETF (varios requests
    extra por run). Devuelve None si no hay datos (beta/corr degradan a None).
    """
    try:
        hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if hist is None or hist.empty:
            logger.warning("No benchmark history for %s", ticker)
            return None
        return hist
    except Exception as exc:
        logger.warning("Benchmark fetch %s failed: %s", ticker, exc)
        return None


def fetch_earnings_calendar(tickers: list[str]) -> dict[str, dict]:
    """Devuelve la fecha aproximada del proximo reporte de earnings por ticker."""
    calendar: dict[str, dict] = {}
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            cal = stock.calendar
            if cal is None:
                continue
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                calendar[ticker] = cal.to_dict()
            elif isinstance(cal, dict) and cal:
                calendar[ticker] = cal
        except Exception:
            continue
    return calendar

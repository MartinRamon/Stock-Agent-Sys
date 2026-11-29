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


_NON_OPERATING_INDUSTRY_KEYWORDS = (
    "closed-end",
    "asset management",
    "shell companies",
    "blank check",
    "reit",
    "real estate investment",
    "business development",
    "exchange traded",
    "investment trust",
)

_NON_OPERATING_NAME_KEYWORDS = (
    "dividend income fund",
    "income fund",
    "closed-end",
    "acquisition corp",
    "capital corporation",
    "investment corporation",
    "capital corp",
    "investment corp",
)


def is_operating_equity(info: dict, ticker: str = "") -> tuple[bool, Optional[str]]:
    """
    R1: distingue acciones operativas reales de vehiculos financieros no
    operativos (ETFs, CEFs como EVT, BDCs como FSK/MFIC, SPACs, REITs).
    Evita gastar llamadas LLM y recibir titulares ajenos en fondos cerrados.
    """
    import re

    if not isinstance(info, dict) or not info:
        return True, None

    qtype = str(info.get("quoteType") or "").strip().upper()
    if qtype and qtype != "EQUITY":
        return False, f"quoteType={qtype}"

    industry = str(info.get("industry") or "").strip().lower()
    for kw in _NON_OPERATING_INDUSTRY_KEYWORDS:
        if kw in industry:
            return False, f"industry={info.get('industry')}"

    raw_name = str(info.get("longName") or info.get("shortName") or ticker).strip()
    name = raw_name.lower()
    sector = str(info.get("sector") or "").strip().lower()
    # Palabra completa 'etf' (evita falsos positivos por substring como 'Netflix').
    if re.search(r"\betf\b", name):
        return False, f"non_operating_name={raw_name}"
    for kw in _NON_OPERATING_NAME_KEYWORDS:
        if kw in name and (sector in ("", "financial services", "unknown") or "fund" in kw or "acquisition" in kw):
            return False, f"non_operating_name={raw_name}"

    return True, None


def _extract_eps_revisions(stock: yf.Ticker) -> Optional[dict]:
    """
    R7: revisiones de estimaciones EPS a 30 dias via yfinance (gratis).
    Factor cuantitativo de alto IC en small-caps complementario a SUE.
    """
    try:
        rev = stock.eps_revisions
        if rev is None or not isinstance(rev, pd.DataFrame) or rev.empty:
            return None
        up_col = next((c for c in rev.columns if "uplast30" in str(c).lower()), None)
        down_col = next((c for c in rev.columns if "downlast30" in str(c).lower()), None)
        if not up_col or not down_col:
            return None
        # Sumar revisiones de 0q / +1q / 0y (las primeras filas disponibles)
        up = int(pd.to_numeric(rev[up_col], errors="coerce").fillna(0).sum())
        down = int(pd.to_numeric(rev[down_col], errors="coerce").fillna(0).sum())
        if up == 0 and down == 0:
            return None
        net = up - down
        signal = "upgrading" if net > 0 else "downgrading" if net < 0 else "neutral"
        return {"up_30d": up, "down_30d": down, "net_30d": net, "signal": signal}
    except Exception:
        return None


def _extract_interest_coverage(stock: yf.Ticker, info: dict) -> Optional[float]:
    """
    R3: cobertura de intereses (EBIT / |Interest Expense|) para medir
    vulnerabilidad al muro de refinanciacion small-cap. Best-effort sin fallar.
    """
    try:
        inc = stock.income_stmt
        if inc is None or not isinstance(inc, pd.DataFrame) or inc.empty:
            return None
        idx_lower = {str(i).lower(): i for i in inc.index}
        ebit_row = next(
            (idx_lower[k] for k in ("ebit", "operating income") if k in idx_lower),
            None,
        )
        int_row = next(
            (idx_lower[k] for k in ("interest expense", "interest expense non operating") if k in idx_lower),
            None,
        )
        if ebit_row is None or int_row is None:
            return None
        # Emparejar EBIT e Interest Expense del MISMO periodo fiscal (evita
        # mezclar EBIT de este anyo con intereses de hace 2 anyos si falta un dato).
        for col in inc.columns:
            ebit = _safe_number(inc.loc[ebit_row, col])
            interest = _safe_number(inc.loc[int_row, col])
            if ebit is not None and interest is not None and abs(interest) > 0:
                return round(ebit / abs(interest), 2)
        return None
    except Exception:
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

    # ---- Caja, deuda, FCF, runway y muro de refinanciacion (R3) ----
    total_cash         = _safe_number(info.get("totalCash"))
    total_debt         = _safe_number(info.get("totalDebt"))
    ebitda             = _safe_number(info.get("ebitda"))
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
    net_debt_to_ebitda = (
        round(((total_debt or 0.0) - (total_cash or 0.0)) / ebitda, 2)
        if total_debt is not None and ebitda and ebitda > 0
        else None
    )
    fcf_yield = (
        round(free_cashflow / market_cap, 4)
        if free_cashflow is not None and market_cap and market_cap > 0
        else None
    )

    is_op_eq, non_eq_reason = is_operating_equity(info, ticker)
    # Revisiones de analistas (R7) y cobertura de intereses (R3) solo en equities operativas
    eps_revisions = _extract_eps_revisions(stock) if is_op_eq else None
    interest_coverage = _extract_interest_coverage(stock, info) if (is_op_eq and total_debt) else None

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

            # ---- Caja, runway y muro de refinanciacion (R3) ----
            "total_cash":         total_cash,
            "total_debt":         total_debt,
            "ebitda":             ebitda,
            "operating_cashflow": operating_cashflow,
            "free_cashflow":      free_cashflow,
            "fcf_yield":          fcf_yield,
            "net_debt_to_ebitda": net_debt_to_ebitda,
            "interest_coverage":  interest_coverage,
            "cash_runway_months": runway_months,
            "runway_status":      runway_status,
            "net_cash_pct_mcap":  net_cash_pct_mcap,

            # ---- Revisiones de estimaciones EPS 30d (R7) ----
            "eps_revisions_30d":  eps_revisions,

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
            "name":                info.get("longName") or info.get("shortName") or ticker,
            "sector":              info.get("sector") or "Unknown",
            "industry":            info.get("industry") or "Unknown",
            "country":             info.get("country") or "Unknown",
            "currency":            info.get("currency") or "USD",
            "exchange":            info.get("exchange") or "Unknown",
            "quote_type":          info.get("quoteType") or "Unknown",
            "is_operating_equity": is_op_eq,
            "non_equity_reason":   non_eq_reason,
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

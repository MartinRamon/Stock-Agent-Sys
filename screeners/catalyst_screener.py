"""
Catalyst screener: identifica tickers con eventos relevantes recientes/proximos.

Sirve para PRIORIZAR candidatos del stock_screener que tengan ademas un
catalizador (earnings, FDA, M&A...). El resultado es un set de tickers
"prioritarios" que el supervisor procesara primero o con mayor preferencia.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _earnings_for_ticker(ticker: str, days_window: int, now: datetime) -> Optional[tuple[str, dict]]:
    """Busca earnings cercano para un ticker. Devuelve (ticker, info) o None."""
    try:
        tk = yf.Ticker(ticker)
        ed = tk.earnings_dates
        if ed is None or not isinstance(ed, pd.DataFrame) or ed.empty:
            return None

        dates = ed.index
        try:
            dates = dates.tz_localize(None) if dates.tz else dates
        except Exception:
            pass

        for date in dates:
            try:
                d = date.to_pydatetime()
            except Exception:
                continue
            diff = (d - now).days
            if abs(diff) <= days_window:
                return ticker, {
                    "earnings_date": d.strftime("%Y-%m-%d"),
                    "days_to": diff,
                    # diff >= 0 (hoy o proximo) = riesgo binario de gap; diff < 0 = PEAD post-earnings
                    "context": "upcoming" if diff >= 0 else "recent",
                }
    except Exception as exc:
        logger.debug("earnings lookup %s failed: %s", ticker, exc)
    return None


def find_upcoming_earnings(
    tickers: list[str],
    days_window: int = 7,
    *,
    max_workers: int = 6,
) -> dict[str, dict]:
    """
    Para cada ticker, comprueba si tiene earnings en el rango
    [hoy - window, hoy + window]. Devuelve dict {ticker: {date, days_to}}.

    Paralelizado para no bloquear el pipeline cuando hay 25 finalistas
    (yfinance.earnings_dates hace 1 request remoto por ticker; antes se
    ejecutaba en serie).
    """
    if not tickers:
        return {}
    out: dict[str, dict] = {}
    now = datetime.now()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_earnings_for_ticker, t, days_window, now) for t in tickers]
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                ticker, info = res
                out[ticker] = info
    if out:
        logger.info("Earnings catalysts: %s", list(out.keys()))
    return out


def find_news_catalysts(
    news_by_ticker: dict[str, list[dict]],
    keywords: list[str],
) -> dict[str, list[str]]:
    """
    Recorre las noticias por ticker (recogidas por news_collector) y marca
    los tickers cuyas noticias contienen alguna keyword catalizadora.
    Devuelve {ticker: [matched_keywords]}.
    """
    out: dict[str, list[str]] = {}
    if not news_by_ticker or not keywords:
        return out
    kws = [k.lower() for k in keywords]
    for ticker, articles in news_by_ticker.items():
        matched: set[str] = set()
        for art in articles:
            text = (
                (art.get("title") or "")
                + " "
                + (art.get("description") or "")
            ).lower()
            for k in kws:
                if k in text:
                    matched.add(k)
        if matched:
            out[ticker] = sorted(matched)
    if out:
        logger.info("News catalysts: %s", out)
    return out


def merge_catalysts(
    earnings: dict[str, dict],
    news: dict[str, list[str]],
    *,
    binary_earnings_window_days: int = 5,
) -> dict[str, dict]:
    """
    Combina earnings y news keywords en un mapping unico por ticker.
    Separa explicitamente:
      - `earnings` con context == "recent" (post-earnings -> PEAD confirmado): +12 boost
      - `earnings` con context == "upcoming" (0 <= days_to <= binary_window):
        riesgo binario de gap que puede saltar el stop -> `binary_earnings_risk=True`
        y boost bajo (+2, solo para garantizar cobertura de noticias sin premiar apuesta binaria).
    """
    all_tickers = set(earnings.keys()) | set(news.keys())
    out: dict[str, dict] = {}
    for t in all_tickers:
        earn = earnings.get(t)
        is_recent = bool(earn and earn.get("context") == "recent")
        days_to = earn.get("days_to") if earn else None
        is_binary_upcoming = bool(
            earn
            and earn.get("context") == "upcoming"
            and days_to is not None
            and 0 <= int(days_to) <= binary_earnings_window_days
        )
        earn_boost = 12 if is_recent else (2 if earn else 0)
        out[t] = {
            "earnings": earn,
            "binary_earnings_risk": is_binary_upcoming,
            "news_keywords": news.get(t, []),
            "priority_boost": earn_boost + len(news.get(t, [])) * 5,
        }
    return out

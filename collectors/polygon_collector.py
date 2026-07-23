"""
Colector Polygon.io (produccion 2026-07) -- velas diarias en bloque.

El endpoint "grouped daily" devuelve el OHLCV de TODO el mercado US en UNA sola
llamada por dia. Poblamos con el un cache local (storage.db.DailyBar) y el
screener lee de ahi: adios al cuello de botella de yfinance (que topaba a ~550
llamadas/ventana), y el universo deja de estar limitado a ~200 tickers.

Plan Basic (gratis, sin tarjeta): 5 llamadas/min, datos EOD -> justo lo que el
screener necesita (velas diarias). El rate limiter respeta ese tope.

Requiere POLYGON_API_KEY. Si falta, polygon_available()=False y el pipeline
sigue con yfinance (degradacion elegante).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import date, datetime, timedelta
from typing import Optional

import requests

from storage.db import get_bars, stored_bar_dates, upsert_daily_bars

logger = logging.getLogger(__name__)

_BASE = "https://api.polygon.io"


def polygon_available() -> bool:
    key = (os.getenv("POLYGON_API_KEY") or "").strip()
    return bool(key) and "REEMPLAZAR" not in key.upper()


def _api_key() -> str:
    return (os.getenv("POLYGON_API_KEY") or "").strip()


class _RateLimiter:
    """Token-bucket simple, thread-safe. Free tier Polygon = 5 req/min."""

    def __init__(self, calls_per_minute: int = 5):
        self._min_interval = 60.0 / max(calls_per_minute, 1)
        self._last = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()


_LIMITER = _RateLimiter(int(os.getenv("POLYGON_CALLS_PER_MIN", "5")))


def fetch_grouped_daily(day: str) -> list[dict]:
    """
    OHLCV de todos los tickers US para `day` (YYYY-MM-DD). Una sola llamada.
    Devuelve filas listas para upsert_daily_bars, o [] si es festivo/finde
    (Polygon devuelve resultsCount=0) o si falla.

    La API key va en la cabecera Authorization (NO como query param): asi no
    aparece en las URLs de los mensajes de error/logs (evita filtrarla).
    """
    _LIMITER.acquire()
    try:
        r = requests.get(
            f"{_BASE}/v2/aggs/grouped/locale/us/market/stocks/{day}",
            params={"adjusted": "true"},
            headers={"Authorization": f"Bearer {_api_key()}"},
            timeout=30,
        )
        if r.status_code == 429:
            logger.warning("Polygon 429 en grouped %s; espera y reintenta luego", day)
            time.sleep(15)
            return []
        r.raise_for_status()
        data = r.json()
    except Exception as exc:
        # str(exc) NO contiene ya la key (va en cabecera), pero saneamos por si acaso.
        logger.warning("Polygon grouped %s fallo: %s", day, str(exc).split("?")[0])
        return []

    out: list[dict] = []
    for b in data.get("results") or []:
        t = b.get("T")
        if not t:
            continue
        out.append({
            "ticker": t.upper(), "date": day,
            "open": b.get("o"), "high": b.get("h"), "low": b.get("l"),
            "close": b.get("c"), "volume": b.get("v"),
        })
    return out


def _trading_days(days_back: int) -> list[str]:
    """
    Dias L-V de los ultimos `days_back` naturales HASTA AYER (str YYYY-MM-DD, ASC).
    Excluye HOY: en el plan free el EOD del dia en curso aun no esta disponible
    (devuelve 403), asi que no tiene sentido pedirlo.
    """
    today = date.today()
    days = []
    for i in range(days_back, 0, -1):   # days_back..1 -> hasta ayer (excluye hoy)
        d = today - timedelta(days=i)
        if d.weekday() < 5:   # 0-4 = lun-vie
            days.append(d.isoformat())
    return days


def update_price_store(days_back: int = 400, max_calls: Optional[int] = None) -> dict:
    """
    Rellena daily_bars con los dias L-V que falten en la ventana `days_back`.
    Idempotente: salta las fechas ya presentes (grouped daily escribe TODOS los
    tickers de un dia, asi que una fecha presente = dia completo). `max_calls`
    limita cuantas llamadas hacer en esta pasada (util con el free tier 5/min:
    el bootstrap de ~1 anyo = ~260 llamadas ~= 52 min; se puede trocear).

    Devuelve stats {days_fetched, bars_inserted, days_pending}.
    """
    if not polygon_available():
        logger.info("POLYGON_API_KEY ausente; update_price_store omitido")
        return {"days_fetched": 0, "bars_inserted": 0, "days_pending": 0}

    have = stored_bar_dates()
    wanted = [d for d in _trading_days(days_back) if d not in have]   # ASC
    if max_calls is not None:
        pending = max(0, len(wanted) - max_calls)
        # Los MAS RECIENTES que falten primero: asi el screener es usable tras
        # la primera tanda (precio actual + 1mo), y el historial (52w/residual)
        # se profundiza en tandas sucesivas.
        wanted = wanted[-max_calls:]
    else:
        pending = 0

    fetched = inserted = 0
    for d in wanted:
        rows = fetch_grouped_daily(d)
        if rows:
            inserted += upsert_daily_bars(rows)
            fetched += 1
    logger.info(
        "Polygon store: %d dias nuevos, %d velas insertadas, %d dias pendientes",
        fetched, inserted, pending + (len(wanted) - fetched),
    )
    return {"days_fetched": fetched, "bars_inserted": inserted,
            "days_pending": pending}


def bars_dataframe(ticker: str, limit_days: int = 400):
    """
    Velas del store como DataFrame OHLCV con DatetimeIndex (columnas Title Case,
    igual que yfinance) para reutilizar la logica del screener. None si no hay.
    """
    import pandas as pd

    rows = get_bars(ticker, limit_days)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "Open", "High", "Low", "Close", "Volume"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df if not df.empty else None

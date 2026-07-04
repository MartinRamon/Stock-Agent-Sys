"""
Colector de short interest de FINRA (dataset oficial `consolidatedShortInterest`).

La FINRA Query API responde SIN autenticacion (rate-limited). Damos:
  - shares_short     : posicion corta actual (acciones)
  - short_ratio      : days-to-cover (autoritativo, mejor que el de yfinance)
  - change_pct       : variacion % vs el periodo anterior (combustible de squeeze)
  - avg_daily_volume : volumen medio diario usado por FINRA
  - settlement_date  : fecha de liquidacion del dato (quincenal)

Si la red falla o no hay filas recientes, devuelve None (degradacion).
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from collectors.stock_collector import _safe_number

logger = logging.getLogger(__name__)

_URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"


def fetch_short_interest(symbol: str, *, months_back: int = 4) -> Optional[dict]:
    """
    Short interest mas reciente para `symbol`. La API esta particionada y solo
    permite ordenar si se fijan todas las claves de particion, asi que pedimos
    un rango de fechas reciente y elegimos el `settlementDate` mayor en cliente.
    """
    floor_date = (datetime.now(timezone.utc) - timedelta(days=31 * months_back)).strftime("%Y%m%d")
    body = {
        "limit": 50,
        "compareFilters": [
            {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": symbol.upper()},
            {"compareType": "GTE", "fieldName": "accountingYearMonthNumber", "fieldValue": floor_date},
        ],
    }
    try:
        r = requests.post(_URL, json=body, headers={"Accept": "application/json"}, timeout=15)
        if r.status_code != 200:
            return None
        rows = r.json()
    except Exception as exc:
        logger.debug("FINRA short interest %s failed: %s", symbol, exc)
        return None

    if not isinstance(rows, list) or not rows:
        return None

    latest = max(rows, key=lambda x: str(x.get("settlementDate", "")))
    shares_short = _safe_number(latest.get("currentShortPositionQuantity"))
    if shares_short is None:
        return None
    return {
        "shares_short":     int(shares_short),
        "short_ratio":      _safe_number(latest.get("daysToCoverQuantity")),
        "change_pct":       _safe_number(latest.get("changePercent")),
        "avg_daily_volume": _safe_number(latest.get("averageDailyVolumeQuantity")),
        "settlement_date":  latest.get("settlementDate"),
        "source":           "finra",
    }

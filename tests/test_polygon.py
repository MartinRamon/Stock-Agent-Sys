"""
Tests deterministicos (offline, sin red ni DB real) del path Polygon:

  1. Parseo de la respuesta grouped-daily -> filas para el store.
  2. _compute_screen_data: mismo dict de criterios desde un DataFrame de velas
     (con market_cap None, como en el path polygon).
  3. _trading_days: solo dias L-V, en orden ASC.

El update_price_store / bars_dataframe tocan la BD y se validan por smoke; aqui
solo la aritmetica aislable.

Uso:
    python -m tests.test_polygon
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_grouped_parse() -> bool:
    print("[1] Parseo grouped-daily...", end=" ")
    try:
        try:
            import requests  # noqa: F401
        except ImportError as imp:
            print(f"SKIP (requests no instalado: {imp})")
            return True
        # Parseo puro: replicamos la transformacion sin llamar a la red.
        from collectors import polygon_collector as pc

        # Monkeypatch requests.get para devolver una respuesta grouped simulada.
        class _Resp:
            status_code = 200
            def raise_for_status(self): pass
            def json(self):
                return {"results": [
                    {"T": "aapl", "o": 10, "h": 11, "l": 9.5, "c": 10.5, "v": 1000},
                    {"T": "MSFT", "o": 20, "h": 21, "l": 19, "c": 20.5, "v": 2000},
                    {"o": 1, "h": 1, "l": 1, "c": 1, "v": 1},   # sin T -> se ignora
                ]}
        orig = pc.requests.get
        pc.requests.get = lambda *a, **k: _Resp()
        pc._LIMITER.acquire = lambda: None   # sin sleep en el test
        # Sin key -> _api_key() vacio, pero fetch_grouped_daily no lo valida (lo
        # hace update_price_store); la llamada mockeada devuelve la respuesta.
        try:
            rows = pc.fetch_grouped_daily("2026-07-10")
        finally:
            pc.requests.get = orig
        assert len(rows) == 2, rows
        assert rows[0]["ticker"] == "AAPL" and rows[0]["date"] == "2026-07-10"
        assert rows[0]["close"] == 10.5 and rows[1]["ticker"] == "MSFT"
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_compute_screen_data() -> bool:
    print("[2] _compute_screen_data desde velas (market_cap None)...", end=" ")
    try:
        try:
            import numpy as np
            import pandas as pd
        except ImportError as imp:
            print(f"SKIP (pandas/numpy no instalados: {imp})")
            return True
        from screeners.stock_screener import _compute_screen_data

        n = 260
        idx = pd.date_range("2025-06-01", periods=n, freq="B")
        close = pd.Series(100 + np.arange(n) * 0.2, index=idx)   # tendencia alcista suave
        df = pd.DataFrame({
            "Open": close, "High": close * 1.01, "Low": close * 0.99,
            "Close": close, "Volume": pd.Series([1_000_000] * n, index=idx),
        })
        data = _compute_screen_data(df, market_cap=None, bench_close=None)
        assert data is not None
        assert data["market_cap"] == 0.0            # None -> 0.0 (diferido)
        assert data["price"] == close.iloc[-1]
        assert data["return_1mo"] is not None and data["return_1mo"] > 0
        assert data["rsi_14"] is not None
        assert data["pct_from_52w_high"] is not None
        assert data["name"] is None                 # el caller pone el ticker
        # Historial insuficiente -> None
        short = df.tail(10)
        assert _compute_screen_data(short, None, None) is None
        # None/empty -> None
        assert _compute_screen_data(None, None, None) is None
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_trading_days() -> bool:
    print("[3] _trading_days: solo L-V, orden ASC...", end=" ")
    try:
        from collectors.polygon_collector import _trading_days

        days = _trading_days(10)
        assert days == sorted(days), "debe ir ASC"
        import datetime as dt
        for d in days:
            wd = dt.date.fromisoformat(d).weekday()
            assert wd < 5, f"{d} es finde"
        print(f"OK ({len(days)} dias habiles en 10 naturales)")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Polygon path tests (offline)")
    print("=" * 60)
    results = [
        test_grouped_parse(),
        test_compute_screen_data(),
        test_trading_days(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

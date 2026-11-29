"""
Smoke test: verifica que el sistema arranca, los imports funcionan,
los collectors Python puro devuelven datos y los indicadores se calculan.

NO requiere ninguna API key de LLM. Sirve para detectar regresiones
en collectors, indicadores y storage sin gastar tokens.

Uso:
    python -m tests.smoke_test
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_imports() -> bool:
    print("[1/4] Imports...", end=" ")
    try:
        import agents.base_agent  # noqa: F401
        import agents.supervisor_agent  # noqa: F401
        import analysis.indicators  # noqa: F401
        import backtesting.backtester  # noqa: F401
        import collectors.news_collector  # noqa: F401
        import collectors.stock_collector  # noqa: F401
        import sandbox.e2b_runner  # noqa: F401
        import storage.db  # noqa: F401

        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_db() -> bool:
    print("[2/4] Storage init...", end=" ")
    try:
        from storage.db import init_db

        init_db()
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_stock_collector() -> bool:
    print("[3/4] Stock collector (AAPL, 1mo)...", end=" ")
    try:
        from collectors.stock_collector import fetch_stock_data

        data = fetch_stock_data(["AAPL"], period="1mo")
        if "AAPL" not in data:
            print("FAIL: no data returned")
            return False
        candles = len(data["AAPL"]["ohlcv"])
        print(f"OK ({candles} candles)")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_indicators() -> bool:
    print("[4/4] Indicators (NVDA, 3mo)...", end=" ")
    try:
        from analysis.indicators import calculate_indicators
        from collectors.stock_collector import fetch_stock_data

        data = fetch_stock_data(["NVDA"], period="3mo")
        if "NVDA" not in data:
            print("SKIP (no data)")
            return True
        ind = calculate_indicators(data["NVDA"]["ohlcv"])
        if not ind:
            print("FAIL: indicators returned None")
            return False
        print(f"OK (rsi_14={ind.get('rsi_14')}, "
              f"ema_alignment={ind.get('ema_alignment')})")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Stock Agent System - Smoke Test (stocks only)")
    print("=" * 60)

    results = [
        test_imports(),
        test_db(),
        test_stock_collector(),
        test_indicators(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Smoke test: verifica que el sistema arranca, los imports funcionan,
los collectors Python puro devuelven datos y los indicadores se calculan.

NO requiere ninguna API key de LLM. Sirve para detectar regresiones
en collectors, indicadores y storage sin gastar tokens.

Uso:
    python -m tests.smoke_test
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_imports() -> bool:
    print("[1/5] Imports...", end=" ")
    try:
        import agents.base_agent  # noqa: F401
        import agents.supervisor_agent  # noqa: F401
        import analysis.indicators  # noqa: F401
        import backtesting.backtester  # noqa: F401
        import collectors.crypto_collector  # noqa: F401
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
    print("[2/5] Storage init...", end=" ")
    try:
        from storage.db import init_db

        init_db()
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_stock_collector() -> bool:
    print("[3/5] Stock collector (AAPL, 1mo)...", end=" ")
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
    print("[4/5] Indicators (NVDA, 3mo)...", end=" ")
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


def test_crypto_collector() -> bool:
    print("[5/5] Crypto collector (bitcoin)...", end=" ")
    try:
        from collectors.crypto_collector import fetch_crypto_data

        data = fetch_crypto_data(["bitcoin"])
        if not data:
            print("SKIP (CoinGecko unreachable)")
            return True
        btc = data[0]
        print(f"OK (BTC ${btc.get('current_price', 0):,.0f}, "
              f"24h: {btc.get('price_change_percentage_24h', 0):+.2f}%)")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Stock Agent System - Smoke Test")
    print("=" * 60)

    results = [
        test_imports(),
        test_db(),
        test_stock_collector(),
        test_indicators(),
        test_crypto_collector(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

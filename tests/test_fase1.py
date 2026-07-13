"""
Tests deterministicos (offline, sin red) de la Fase 1:

  1. Entrada EJECUTABLE: Open de la primera sesion >= fecha del pick (no el
     cierre previo) y Close mas cercano al horizonte con tolerancia.
  2. Path/hit flags puros sobre extremos y niveles re-derivados.
  3. Agregacion del scorecard del critico (keep/trim/veto).

Uso:
    python -m tests.test_fase1
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _hist():
    import pandas as pd
    idx = pd.date_range("2026-07-06", periods=5, freq="B")  # lun 6 .. vie 10
    return pd.DataFrame({
        "Open":  [10.0, 11.0, 10.5, 10.8, 11.2],
        "High":  [10.6, 11.9, 10.9, 11.5, 11.6],
        "Low":   [9.7, 10.6, 10.0, 10.5, 10.9],
        "Close": [10.4, 11.5, 10.2, 11.1, 11.4],
    }, index=idx)


def test_executable_entry() -> bool:
    # El pick se decide a las 07:00 (pre-apertura) del martes 7: la entrada
    # ejecutable es el OPEN del martes (11.0), no el cierre del lunes (10.4).
    print("[1] Entrada ejecutable (Open de la 1a sesion >= pick)...", end=" ")
    try:
        from backtesting.backtester import _close_nearest, _first_open_on_or_after

        hist = _hist()
        assert _first_open_on_or_after(hist, datetime(2026, 7, 7, 5, 0)) == 11.0
        # Pick en sabado 11 -> no hay sesion posterior en el df -> None
        assert _first_open_on_or_after(hist, datetime(2026, 7, 11)) is None
        # Close mas cercano: el jueves 9 -> 11.1; fuera de tolerancia -> None
        assert _close_nearest(hist, datetime(2026, 7, 9)) == 11.1
        assert _close_nearest(hist, datetime(2026, 7, 20), tolerance_days=3) is None
        # df vacio / None
        assert _first_open_on_or_after(None, datetime(2026, 7, 7)) is None
        assert _close_nearest(None, datetime(2026, 7, 7)) is None
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_path_and_hit_flags() -> bool:
    print("[2] Extremos del path + hit flags con niveles...", end=" ")
    try:
        from backtesting.backtester import _hit_flags_from_extremes, _path_extremes

        hist = _hist()
        # Ventana mar 7 .. jue 9: High max = 11.9 (martes), Low min = 10.0 (miercoles)
        hi, lo = _path_extremes(hist, datetime(2026, 7, 7), datetime(2026, 7, 9))
        assert hi == 11.9 and lo == 10.0, (hi, lo)

        # Niveles sobre entrada ejecutable 11.0: target +8% = 11.88, stop -9% = 10.01
        t, s = _hit_flags_from_extremes(hi, lo, 11.88, 10.01)
        assert t is True and s is True          # ambos tocados (convencion: stop primero)
        t, s = _hit_flags_from_extremes(hi, lo, 12.5, 9.5)
        assert t is False and s is False        # ninguno tocado
        t, s = _hit_flags_from_extremes(None, None, 12.5, 9.5)
        assert t is None and s is None          # path no resoluble
        t, s = _hit_flags_from_extremes(hi, lo, None, None)
        assert t is False and s is False        # sin niveles definidos
        # Ventana sin velas -> (None, None)
        hi2, lo2 = _path_extremes(hist, datetime(2026, 8, 1), datetime(2026, 8, 5))
        assert hi2 is None and lo2 is None
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_series_nearest() -> bool:
    print("[3] Serie crypto: valor mas cercano con tolerancia...", end=" ")
    try:
        import pandas as pd
        from backtesting.backtester import _series_nearest

        s = pd.Series(
            [1.0, 1.1, 1.2],
            index=pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03"]),
        )
        assert _series_nearest(s, datetime(2026, 7, 2)) == 1.1
        assert _series_nearest(s, datetime(2026, 7, 5)) == 1.2      # ±3d
        assert _series_nearest(s, datetime(2026, 7, 20)) is None    # fuera de tolerancia
        assert _series_nearest(None, datetime(2026, 7, 2)) is None
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_scorecard_aggregation() -> bool:
    print("[4] Agregacion del scorecard del critico...", end=" ")
    try:
        from analysis.performance import _aggregate_verdicts

        rows = [
            ("keep", 12.0), ("keep", -4.0), ("KEEP", 10.0),   # case-insensitive
            ("trim", 2.0), ("trim", None),                     # None se ignora
            ("veto", -15.0), ("veto", -5.0),
        ]
        out = _aggregate_verdicts(rows)
        by = {o["verdict"]: o for o in out}
        assert by["keep"]["n"] == 3 and abs(by["keep"]["mean_return"] - 6.0) < 0.01
        assert by["keep"]["win_rate"] == 66.7
        assert by["trim"]["n"] == 1
        assert by["veto"]["mean_return"] == -10.0 and by["veto"]["win_rate"] == 0.0
        assert _aggregate_verdicts([]) == []
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Fase 1 tests (offline)")
    print("=" * 60)
    results = [
        test_executable_entry(),
        test_path_and_hit_flags(),
        test_series_nearest(),
        test_scorecard_aggregation(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

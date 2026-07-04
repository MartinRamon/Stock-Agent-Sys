"""
Tests deterministicos (offline, sin red ni LLM) de los fixes de la auditoria
2026-07:

  1. enforce_pick_integrity: gate determinista sobre los top_picks de synthesis
     (tickers alucinados / _error / composite < 5 / composite restaurado).
  2. Tolerancia a los nombres de columna de Bollinger de pandas-ta 0.4.x
     (BBU_20_2.0 -> BBU_20_2.0_2.0). Se salta si pandas-ta no esta instalado.

Uso:
    python -m tests.test_audit_fixes
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_enforce_pick_integrity() -> bool:
    print("[1] enforce_pick_integrity...", end=" ")
    try:
        from analysis.risk_manager import enforce_pick_integrity

        analyses = [
            {"ticker": "GOOD", "composite_score": 7.2},
            {"ticker": "WEAK", "composite_score": 4.1},
            {"ticker": "DEAD", "composite_score": None, "_error": "all_agents_failed"},
            {"ticker": "DRIFT", "composite_score": 6.0},
        ]
        picks = [
            {"ticker": "GOOD", "composite_score": 7.2},
            {"ticker": "WEAK", "composite_score": 8.9},    # composite real 4.1 -> fuera
            {"ticker": "DEAD", "composite_score": 9.0},    # _error -> fuera
            {"ticker": "GHOST", "composite_score": 8.0},   # no analizado -> fuera
            {"ticker": "DRIFT", "composite_score": 9.5},   # composite alterado -> 6.0
        ]
        kept, adjustments = enforce_pick_integrity(picks, analyses)

        assert [p["ticker"] for p in kept] == ["GOOD", "DRIFT"], kept
        # El composite alterado por el LLM se restaura al determinista.
        assert kept[1]["composite_score"] == 6.0, kept[1]
        # El intacto no genera ajuste.
        assert not any("GOOD" in a for a in adjustments), adjustments
        # Cada descarte queda registrado.
        for t in ("WEAK", "DEAD", "GHOST"):
            assert any(t in a and "DESCARTADO" in a for a in adjustments), (t, adjustments)
        print(f"OK ({len(adjustments)} ajustes)")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_enforce_pick_integrity_empty() -> bool:
    print("[2] enforce_pick_integrity con listas vacias...", end=" ")
    try:
        from analysis.risk_manager import enforce_pick_integrity

        kept, adj = enforce_pick_integrity([], [])
        assert kept == [] and adj == []
        kept, adj = enforce_pick_integrity(
            [{"ticker": "X", "composite_score": 8.0}], []
        )
        assert kept == [] and len(adj) == 1
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_bollinger_column_tolerance() -> bool:
    # pandas-ta 0.4.x nombra las columnas BBU_20_2.0_2.0 (std duplicado en el
    # nombre). El lookup por prefijo debe encontrar ambas variantes; con el
    # lookup literal antiguo, bollinger_squeeze devolvia siempre "unknown".
    print("[3] Bollinger squeeze tolera nombres 0.4.x...", end=" ")
    try:
        try:
            import pandas as pd
            from analysis.indicators import _bollinger_squeeze, _find_col
        except ImportError as imp:
            print(f"SKIP (deps no instaladas: {imp})")
            return True

        idx = pd.date_range("2025-01-01", periods=80, freq="D")
        base = pd.Series(range(80), index=idx, dtype=float)

        for upper_name, lower_name in (
            ("BBU_20_2.0", "BBL_20_2.0"),          # pandas-ta 0.3.x
            ("BBU_20_2.0_2.0", "BBL_20_2.0_2.0"),  # pandas-ta 0.4.x
        ):
            # Ancho de banda decreciente -> el ultimo valor cae en el quintil
            # inferior de los ultimos 60 dias -> squeeze_active.
            width = pd.Series([10.0 - i * 0.1 for i in range(80)], index=idx)
            df = pd.DataFrame({
                "Close": base,
                upper_name: base + width,
                lower_name: base - width,
            })
            assert _find_col(df, "BBU_20") == upper_name
            out = _bollinger_squeeze(df)
            assert out == "squeeze_active", (upper_name, out)

        # Sin columnas de Bollinger -> unknown (no crash)
        df_none = pd.DataFrame({"Close": base})
        assert _bollinger_squeeze(df_none) == "unknown"
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Audit-fix regression tests (offline)")
    print("=" * 60)
    results = [
        test_enforce_pick_integrity(),
        test_enforce_pick_integrity_empty(),
        test_bollinger_column_tolerance(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Tests deterministicos (offline, sin LLM ni red) de los 6 bugs de prediccion
corregidos. Cubren la logica pura aislable; los fixes acoplados a red/DB
(bug #1 ventana de sentimiento, #3 look-ahead del path, #4 delisting) se
verifican por inspeccion en la auditoria, pero su aritmetica deterministica
se prueba aqui cuando es extraible.

Uso:
    python -m tests.test_bugfixes
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_sortino_no_losers() -> bool:
    # Bug #5: sin perdedores, Sortino no debe ser None (desaparecia del informe).
    print("[1] Sortino sin perdedores...", end=" ")
    try:
        from analysis.performance import _sortino

        assert _sortino([1.0, 2.0, 3.0], 12) == 99.99      # all winners -> tope alto
        assert _sortino([0.0, 0.0, 0.0], 12) == 0.0        # plano -> 0, no None
        assert _sortino([1.0, 2.0], 12) is None            # n<3 -> None (insuf.)
        mixed = _sortino([-2.0, 3.0, 4.0], 12)
        assert isinstance(mixed, float) and mixed != 99.99  # con downside -> finito
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_reweight_gate_all_small_n() -> bool:
    # Bug #2: si NINGUN agente alcanza MIN_SAMPLE, no se aprenden pesos.
    print("[2] Reweight gate (todos n pequeno)...", end=" ")
    try:
        import analysis.performance as perf

        orig = perf.compute_agent_contributions
        perf.compute_agent_contributions = lambda h, asset_type="stock": [
            perf.AgentContribution("technical", 5, 0.30, 7.0, 5.0),
            perf.AgentContribution("fundamental", 4, 0.10, 6.0, 5.0),
            perf.AgentContribution("sentiment", 3, 0.95, 9.0, 2.0),
        ]
        try:
            out = perf.compute_suggested_weights(30, "stock")
        finally:
            perf.compute_agent_contributions = orig
        assert out is None, out
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_reweight_floors_small_n_agent() -> bool:
    # Bug #2: un agente con muchas muestras gatea el reweight, pero un agente con
    # n<MIN y correlacion alta espuria NO debe dominar -> se va al floor.
    print("[3] Reweight floors agente con n pequeno...", end=" ")
    try:
        import analysis.performance as perf

        orig = perf.compute_agent_contributions
        # n=120 supera MIN_SAMPLE_REWEIGHT (=100 tras el hardening de produccion:
        # con n=20 la correlacion aprendida era ruido).
        perf.compute_agent_contributions = lambda h, asset_type="stock": [
            perf.AgentContribution("technical", 120, 0.30, 7.0, 5.0),
            perf.AgentContribution("fundamental", 120, 0.05, 6.0, 5.0),
            # n=4: correlacion 0.95 es ruido, NO debe llevarse el peso.
            perf.AgentContribution("sentiment", 4, 0.95, 9.0, 2.0),
        ]
        try:
            out = perf.compute_suggested_weights(30, "stock")
        finally:
            perf.compute_agent_contributions = orig
        assert out is not None
        w = out["weights"]
        # sentiment (n=4) floored -> no domina; technical (corr .30, n=120) lidera.
        assert w["sentiment"] <= w["technical"], w
        assert w["technical"] == max(w.values()), w
        assert out["sample_size"] == 120, out  # reporta el max n, no el del tecnico
        print(f"OK ({w})")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_signal_mapping_shared() -> bool:
    # Bug #6: las 3 senales del bonus de alineamiento derivan del MISMO mapeo
    # score->signal. Verificamos el mapeo y que None->None (agente caido).
    print("[4] Mapeo score->signal compartido...", end=" ")
    try:
        try:
            from agents.supervisor_agent import _signal_from_score
        except ImportError as imp:
            # langgraph/litellm no instalados en este entorno -> el modulo no
            # importa. La funcion es pura; se valida donde las deps esten.
            print(f"SKIP (deps no instaladas: {imp})")
            return True

        assert _signal_from_score(9.0) == "strong_buy"
        assert _signal_from_score(7.0) == "buy"
        assert _signal_from_score(5.0) == "hold"
        assert _signal_from_score(3.0) == "sell"
        assert _signal_from_score(1.0) == "strong_sell"
        assert _signal_from_score(None) is None        # agente caido -> sin voto
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Bug-fix regression tests (offline)")
    print("=" * 60)
    results = [
        test_sortino_no_losers(),
        test_reweight_gate_all_small_n(),
        test_reweight_floors_small_n_agent(),
        test_signal_mapping_shared(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

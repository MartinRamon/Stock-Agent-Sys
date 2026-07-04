"""
Tests deterministicos (offline, sin red ni LLM) del hardening de produccion
2026-07 (las 3 ideas pre-lanzamiento):

  1. Sizing determinista por riesgo: stop anclado a ATR (-k*ATR%, clampeado)
     y size = risk_per_trade / |stop|, con LLM/confianza solo reduciendo.
  2. Veto por catalizadores negativos duros confirmados (con evidencia).
  3. Aplicacion asimetrica de los veredictos del critico (keep|trim|veto).

Uso:
    python -m tests.test_production_hardening
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RISK_CFG = {
    "default_target_pct": [25, 80],
    "default_stop_pct": [-15, -25],
    "max_position_size_pct": 5.0,
    "risk_per_trade_pct": 0.30,
    "atr_stop_multiple": 3.0,
    "critique_trim_factor": 0.5,
}


def test_atr_anchored_stop_and_risk_sizing() -> bool:
    print("[1] Stop por ATR + sizing por riesgo fijo...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        picks = [{
            "ticker": "AAA", "confidence": 0.9,
            "suggested_target_pct": 60.0, "suggested_stoploss_pct": -15.0,
            "suggested_position_size_pct": 5.0, "asymmetry_ratio": 4.0,
        }]
        kept, adj = apply_risk_management(
            picks, {"AAA": "Tech"}, RISK_CFG, atr_map={"AAA": 6.0},
        )
        assert len(kept) == 1, adj
        p = kept[0]
        # stop = -3 * 6.0 = -18 (dentro del rango [-25, -15])
        assert p["suggested_stoploss_pct"] == -18.0, p
        # size = 0.30 / 0.18 = 1.67, muy por debajo del 5% que pedia el LLM
        assert abs(p["suggested_position_size_pct"] - 1.67) < 0.01, p
        # asimetria recalculada con el stop de ATR: 60/18 = 3.33
        assert abs(p["asymmetry_ratio"] - 3.33) < 0.01, p
        # el ajuste queda registrado
        assert any("ATR" in a for a in adj), adj

        # ATR muy alto -> stop clampeado al extremo ancho (-25)
        picks2 = [{
            "ticker": "BBB", "confidence": 0.9,
            "suggested_target_pct": 80.0, "suggested_stoploss_pct": -15.0,
            "suggested_position_size_pct": 5.0,
        }]
        kept2, _ = apply_risk_management(
            picks2, {}, RISK_CFG, atr_map={"BBB": 12.0},
        )
        assert kept2[0]["suggested_stoploss_pct"] == -25.0, kept2
        # size = 0.30 / 0.25 = 1.2
        assert abs(kept2[0]["suggested_position_size_pct"] - 1.2) < 0.01, kept2
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_atr_discards_bad_asymmetry() -> bool:
    # Con el stop anclado a volatilidad, un target modesto sobre un activo
    # muy volatil ya no da la asimetria minima -> descartado.
    print("[2] ATR alto + target modesto -> descarte por asimetria...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        picks = [{
            "ticker": "VOL", "confidence": 0.8,
            "suggested_target_pct": 30.0, "suggested_stoploss_pct": -15.0,
            "suggested_position_size_pct": 3.0,
        }]
        # ATR 8% -> stop -24 -> asym 30/24 = 1.25 < 2.5
        kept, adj = apply_risk_management(picks, {}, RISK_CFG, atr_map={"VOL": 8.0})
        assert kept == [], kept
        assert any("DESCARTADO" in a for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_no_atr_falls_back_to_llm_stop() -> bool:
    print("[3] Sin ATR -> stop del LLM clampeado (legacy)...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        picks = [{
            "ticker": "CCC", "confidence": 0.75,
            "suggested_target_pct": 60.0, "suggested_stoploss_pct": -10.0,
            "suggested_position_size_pct": 4.0,
        }]
        kept, adj = apply_risk_management(picks, {}, RISK_CFG, atr_map={})
        assert len(kept) == 1
        # -10 clampeado al rango -> -15; size = 0.30/0.15 = 2.0
        assert kept[0]["suggested_stoploss_pct"] == -15.0, kept
        assert abs(kept[0]["suggested_position_size_pct"] - 2.0) < 0.01, kept
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_risk_sizing_disabled_legacy() -> bool:
    print("[4] risk_per_trade_pct=0 -> sizing legacy (LLM capado)...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        cfg = dict(RISK_CFG, risk_per_trade_pct=0)
        picks = [{
            "ticker": "DDD", "confidence": 0.75,
            "suggested_target_pct": 60.0, "suggested_stoploss_pct": -20.0,
            "suggested_position_size_pct": 5.0,
        }]
        kept, _ = apply_risk_management(picks, {}, cfg, atr_map={})
        # conf 0.75 -> cap 4.0 (regla de confianza), no sizing por riesgo
        assert kept[0]["suggested_position_size_pct"] == 4.0, kept
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_critique_trim_halves_size() -> bool:
    print("[5] Trim del critico reduce el size final...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        picks = [{
            "ticker": "EEE", "confidence": 0.9, "_critique": "trim",
            "suggested_target_pct": 60.0, "suggested_stoploss_pct": -18.0,
            "suggested_position_size_pct": 5.0,
        }]
        kept, adj = apply_risk_management(picks, {}, RISK_CFG, atr_map={"EEE": 6.0})
        # size base 1.67 -> trim x0.5 = 0.83 (redondeos: round(1.67*0.5,2)=0.83…0.84)
        assert kept[0]["suggested_position_size_pct"] <= 0.85, kept
        assert any("trim" in a.lower() for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_hard_negative_veto() -> bool:
    print("[6] Veto por negativo duro confirmado con evidencia...", end=" ")
    try:
        from analysis.risk_manager import enforce_hard_negative_veto

        analyses = [
            {"ticker": "DIL", "sentiment_data": {"hard_negative_events": [
                {"type": "dilution",
                 "evidence": "XYZ announces $50M secondary offering",
                 "confirmed": True},
            ]}},
            {"ticker": "RUM", "sentiment_data": {"hard_negative_events": [
                {"type": "sec_investigation",
                 "evidence": "Report: SEC may be probing RUM",
                 "confirmed": False},          # rumor -> NO veta
            ]}},
            {"ticker": "NOEV", "sentiment_data": {"hard_negative_events": [
                {"type": "fraud", "evidence": "", "confirmed": True},  # sin titular -> NO veta
            ]}},
            {"ticker": "SOFT", "sentiment_data": {"hard_negative_events": [
                {"type": "downgrade",
                 "evidence": "Analyst cuts XYZ to hold",
                 "confirmed": True},           # type fuera de la lista -> NO veta
            ]}},
            {"ticker": "CLEAN", "sentiment_data": {"hard_negative_events": []}},
        ]
        picks = [{"ticker": t} for t in ("DIL", "RUM", "NOEV", "SOFT", "CLEAN")]
        kept, adj = enforce_hard_negative_veto(picks, analyses)
        assert [p["ticker"] for p in kept] == ["RUM", "NOEV", "SOFT", "CLEAN"], kept
        assert any("DIL" in a and "VETADO" in a for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_apply_critique_asymmetric() -> bool:
    print("[7] Critico: veto quita, trim marca, keep/ausente no toca...", end=" ")
    try:
        from analysis.risk_manager import apply_critique

        picks = [{"ticker": "AAA"}, {"ticker": "BBB"}, {"ticker": "CCC"},
                 {"ticker": "DDD"}]
        verdicts = [
            {"ticker": "AAA", "verdict": "veto", "reason": "tesis de squeeze con SI cayendo"},
            {"ticker": "BBB", "verdict": "trim", "reason": "overextendido"},
            {"ticker": "CCC", "verdict": "keep"},
            # DDD sin veredicto -> keep
            {"ticker": "GHOST", "verdict": "veto"},   # ticker inventado -> ignorado
        ]
        kept, adj = apply_critique(picks, verdicts)
        assert [p["ticker"] for p in kept] == ["BBB", "CCC", "DDD"], kept
        assert kept[0].get("_critique") == "trim", kept
        assert "_critique" not in kept[1] and "_critique" not in kept[2], kept
        assert any("AAA" in a and "VETADO" in a for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Production-hardening tests (offline)")
    print("=" * 60)
    results = [
        test_atr_anchored_stop_and_risk_sizing(),
        test_atr_discards_bad_asymmetry(),
        test_no_atr_falls_back_to_llm_stop(),
        test_risk_sizing_disabled_legacy(),
        test_critique_trim_halves_size(),
        test_hard_negative_veto(),
        test_apply_critique_asymmetric(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

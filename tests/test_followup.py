"""
Tests deterministicos (offline, sin red ni DB) del seguimiento de picks entre
runs (analysis/followup.py): clasificacion repeat vs nueva, guias por delta de
composite, y watch-list de picks previos fuera del top de hoy.

Uso:
    python -m tests.test_followup
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_classify_repeats() -> bool:
    print("[1] classify_repeats: etiquetado y guias por delta...", end=" ")
    try:
        from analysis.followup import classify_repeats

        recent = {
            "SOUN": {"ticker": "SOUN", "picked_at": "2026-07-04", "composite_score": 7.1},
            "UPST": {"ticker": "UPST", "picked_at": "2026-07-04", "composite_score": 5.1},
            "WEAK": {"ticker": "WEAK", "picked_at": "2026-07-01", "composite_score": 8.0},
            "NONUM": {"ticker": "NONUM", "picked_at": "2026-07-02", "composite_score": None},
        }
        picks = [
            {"ticker": "SOUN", "composite_score": 8.2},   # +1.1 -> fortalece
            {"ticker": "upst", "composite_score": 5.2},   # +0.1 -> intacta (case-insensitive)
            {"ticker": "WEAK", "composite_score": 6.5},   # -1.5 -> debilita
            {"ticker": "NONUM", "composite_score": 6.0},  # prev None -> sin comparacion
            {"ticker": "FRESH", "composite_score": 7.0},  # no reciente -> nueva
        ]
        n = classify_repeats(picks, recent)
        assert n == 4, n
        assert picks[0]["_followup"]["delta"] == 1.1
        assert "FORTALECE" in picks[0]["_followup"]["guidance"]
        assert "intacta" in picks[1]["_followup"]["guidance"]
        assert "DEBILITA" in picks[2]["_followup"]["guidance"]
        assert picks[3]["_followup"]["delta"] is None
        assert "sin comparacion" in picks[3]["_followup"]["guidance"]
        assert "_followup" not in picks[4]
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_followup_watch() -> bool:
    print("[2] build_followup_watch: salida/mantener/no-screener...", end=" ")
    try:
        from analysis.followup import build_followup_watch

        recent = {
            "INTOP": {"ticker": "INTOP", "picked_at": "2026-07-04", "composite_score": 7.0},
            "SICK": {"ticker": "SICK", "picked_at": "2026-07-04", "composite_score": 6.8},
            "SELLR": {"ticker": "SELLR", "picked_at": "2026-07-03", "composite_score": 6.0},
            "FINE": {"ticker": "FINE", "picked_at": "2026-07-02", "composite_score": 6.2},
            "GONE": {"ticker": "gone-coin", "picked_at": "2026-07-01", "composite_score": 5.9},
        }
        analyses = [
            {"ticker": "SICK", "composite_score": 4.1, "recommendation": "hold"},   # <5 -> SALIDA
            {"ticker": "SELLR", "composite_score": 5.6, "recommendation": "sell"},  # sell -> SALIDA
            {"ticker": "FINE", "composite_score": 6.0, "recommendation": "buy"},    # ok -> mantener
            # GONE no analizado hoy -> no paso screener
        ]
        watch = build_followup_watch(recent, ["INTOP"], analyses)
        by = {w["ticker"].upper(): w for w in watch}

        assert "INTOP" not in by                       # esta en el top de hoy -> fuera del watch
        assert "SALIDA" in by["SICK"]["guidance"]
        assert "SALIDA" in by["SELLR"]["guidance"]
        assert "mantener" in by["FINE"]["guidance"]
        assert "no paso el screener" in by["GONE-COIN"]["status"]
        # display conserva el ticker original (crypto en minusculas)
        assert by["GONE-COIN"]["ticker"] == "gone-coin"
        assert len(watch) == 4, watch
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_empty_inputs() -> bool:
    print("[3] entradas vacias (sin historico / sin picks)...", end=" ")
    try:
        from analysis.followup import build_followup_watch, classify_repeats

        picks = [{"ticker": "AAA", "composite_score": 7.0}]
        assert classify_repeats(picks, {}) == 0
        assert "_followup" not in picks[0]
        assert build_followup_watch({}, [], []) == []
        # historico sin picks hoy: todos van al watch
        recent = {"OLD": {"ticker": "OLD", "picked_at": "2026-07-01", "composite_score": 6.0}}
        watch = build_followup_watch(recent, [], [])
        assert len(watch) == 1 and "no paso el screener" in watch[0]["status"]
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Follow-up tests (offline)")
    print("=" * 60)
    results = [
        test_classify_repeats(),
        test_followup_watch(),
        test_empty_inputs(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

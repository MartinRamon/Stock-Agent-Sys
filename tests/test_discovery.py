"""
Tests deterministicos (offline, sin red ni LLM) de la logica pura de los
carriles de DESCUBRIMIENTO multi-lane (fix del cuello de botella de recall):

  - momentum residual (Blitz/Huij/Martens)
  - SUE / PEAD (Foster-Olsen-Shevlin, paseo aleatorio estacional)
  - predicados de carril (squeeze / insider-cluster / SUE / residual)
  - bonus de score de carril de senal

Solo se prueba la aritmetica pura (numpy/pandas/statistics). El I/O de red
(FINRA / EDGAR) degrada con elegancia y se valida por inspeccion.

Uso:
    python -m tests.test_discovery
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_residual_momentum() -> bool:
    # Una accion que es EXACTAMENTE beta*bench+alpha no tiene fuerza propia ->
    # residual ~0. Una con deriva idiosincratica en la FORMACION (subventana
    # reciente excluyendo el ultimo mes) -> residual claramente > 0.
    # Regresion anti-degeneracion: deriva SOLO en el skip (crash del ultimo
    # mes) NO debe producir un residual positivo grande (el bug original
    # media exactamente -sum(skip) y premiaba a los que acababan de hundirse).
    # Insuficientes observaciones -> None.
    print("[1] Momentum residual...", end=" ")
    try:
        import numpy as np
        from screeners.stock_screener import compute_residual_momentum

        n, skip, formation = 252, 21, 105
        rng = np.arange(n, dtype=float)
        bench = 0.01 * np.sin(rng / 3.0)          # patron fijo, media ~0

        # Caso 1: pura beta (sin idiosincrasia) -> ~0
        pure = 0.8 * bench + 0.0003
        rm0 = compute_residual_momentum(pure, bench, skip=skip, formation=formation)
        assert rm0 is not None and abs(rm0) < 0.5, rm0

        # Caso 2: deriva idiosincratica POSITIVA en la ventana de formacion
        extra = np.zeros(n)
        extra[-(formation + skip):-skip] = 0.002   # +0.2%/dia idiosincratico
        up = 0.8 * bench + 0.0003 + extra
        rm1 = compute_residual_momentum(up, bench, skip=skip, formation=formation)
        assert rm1 is not None and rm1 > 5.0, rm1
        assert rm1 > rm0, (rm0, rm1)

        # Caso 3 (anti-degeneracion): crash idiosincratico SOLO en el ultimo
        # mes. El bug original devolvia ~+4.2% (recompensaba la caida); la
        # version corregida debe quedarse cerca de 0.
        crash = np.zeros(n)
        crash[-skip:] = -0.002
        down = 0.8 * bench + 0.0003 + crash
        rm2 = compute_residual_momentum(down, bench, skip=skip, formation=formation)
        assert rm2 is not None and abs(rm2) < 3.0, rm2

        # Caso 4: insuficiente historico (< formation + skip + 60) -> None
        assert compute_residual_momentum(
            np.ones(150), np.ones(150), skip=skip, formation=formation
        ) is None
        print(f"OK (pure={rm0}, up={rm1}, crash_skip={rm2})")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_compute_sue() -> bool:
    # Sorpresa interanual grande en el ultimo trimestre -> SUE alto.
    # Diferencias planas -> std 0 -> None. Pocas diferencias -> None.
    print("[2] SUE (paseo aleatorio estacional)...", end=" ")
    try:
        from collectors.sec_collector import _compute_sue

        by_q = {
            (2020, "Q1"): 10, (2020, "Q2"): 10, (2020, "Q3"): 10,
            (2021, "Q1"): 11, (2021, "Q2"): 11, (2021, "Q3"): 11,
            (2022, "Q1"): 12, (2022, "Q2"): 12, (2022, "Q3"): 20,
        }
        sue = _compute_sue(by_q)
        assert sue is not None and sue > 2.0, sue       # Q3 2022 dispara

        # Sin sorpresas (todas las diffs iguales) -> std 0 -> None
        flat = {
            (2020, "Q1"): 10, (2021, "Q1"): 11, (2022, "Q1"): 12, (2023, "Q1"): 13,
            (2020, "Q2"): 10, (2021, "Q2"): 11, (2022, "Q2"): 12, (2023, "Q2"): 13,
        }
        assert _compute_sue(flat) is None, _compute_sue(flat)

        # Historico insuficiente (< 4 diffs) -> None
        assert _compute_sue({(2021, "Q1"): 11, (2020, "Q1"): 10}) is None
        print(f"OK (sue={sue})")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_quarterly_flow_filters_ytd() -> bool:
    # _quarterly_flow debe quedarse SOLO con duraciones de ~1 trimestre y
    # descartar las acumuladas YTD (6/9 meses) que los 10-Q tambien reportan.
    print("[3] _quarterly_flow descarta YTD...", end=" ")
    try:
        from collectors.sec_collector import _quarterly_flow

        facts = {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
            {"val": 10, "start": "2021-01-01", "end": "2021-03-31", "fy": 2021, "fp": "Q1", "form": "10-Q"},
            {"val": 12, "start": "2021-04-01", "end": "2021-06-30", "fy": 2021, "fp": "Q2", "form": "10-Q"},
            # YTD 6 meses (~181 dias) -> debe ser DESCARTADO
            {"val": 22, "start": "2021-01-01", "end": "2021-06-30", "fy": 2021, "fp": "Q2", "form": "10-Q"},
            # Anual (~365 dias) -> descartado
            {"val": 40, "start": "2021-01-01", "end": "2021-12-31", "fy": 2021, "fp": "FY", "form": "10-K"},
        ]}}}}
        out = _quarterly_flow(facts, ("NetIncomeLoss",))
        assert out == {(2021, "Q1"): 10.0, (2021, "Q2"): 12.0}, out
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_lane_predicates() -> bool:
    # Predicados puros: devuelven motivo si cruzan umbral, None si no / payload vacio.
    print("[4] Predicados de carril...", end=" ")
    try:
        from screeners.stock_screener import (
            _is_cluster_buy, _is_squeeze_setup, _residual_qualifies, _sue_qualifies,
        )

        # residual
        assert _residual_qualifies({"residual_momentum": 15.0}, {"min_pct": 10}) is not None
        assert _residual_qualifies({"residual_momentum": 5.0}, {"min_pct": 10}) is None
        assert _residual_qualifies({"residual_momentum": None}, {"min_pct": 10}) is None

        # squeeze: dtc alto Y SI subiendo
        cfg_sq = {"min_days_to_cover": 5.0, "min_si_change_pct": 5.0}
        assert _is_squeeze_setup({"short_ratio": 7.0, "change_pct": 10.0}, cfg_sq) is not None
        assert _is_squeeze_setup({"short_ratio": 7.0, "change_pct": 1.0}, cfg_sq) is None   # SI no sube
        assert _is_squeeze_setup({"short_ratio": 2.0, "change_pct": 10.0}, cfg_sq) is None  # dtc bajo
        assert _is_squeeze_setup({"short_ratio": 7.0, "change_pct": None}, cfg_sq) is None  # sin dato
        assert _is_squeeze_setup(None, cfg_sq) is None

        # insider cluster: >=N compras, valor minimo, neto positivo
        cfg_in = {"min_buyers": 2, "min_value_usd": 100_000}
        assert _is_cluster_buy({"n_buys": 3, "value_usd": 200_000, "net_shares": 5000}, cfg_in) is not None
        assert _is_cluster_buy({"n_buys": 1, "value_usd": 200_000, "net_shares": 5000}, cfg_in) is None
        assert _is_cluster_buy({"n_buys": 3, "value_usd": 200_000, "net_shares": -5000}, cfg_in) is None
        assert _is_cluster_buy(None, cfg_in) is None

        # SUE
        assert _sue_qualifies(2.0, {"min_sue": 1.5}) is not None
        assert _sue_qualifies(1.0, {"min_sue": 1.5}) is None
        assert _sue_qualifies(None, {"min_sue": 1.5}) is None
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_signal_lane_bonus() -> bool:
    # El bonus suma por carril y se topa en 40 para no dominar el score.
    print("[5] Bonus de carril de senal...", end=" ")
    try:
        from screeners.stock_screener import _signal_lane_bonus

        assert _signal_lane_bonus([]) == 0.0
        assert _signal_lane_bonus(["residual_mom=12%"]) == 12.0
        assert _signal_lane_bonus(["insider_cluster n_buys=3 $200k"]) == 22.0
        # suma topada a 40
        big = ["insider_cluster x", "squeeze x", "SUE=3", "residual_mom=20%"]
        assert _signal_lane_bonus(big) == 40.0, _signal_lane_bonus(big)
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Discovery multi-lane tests (offline)")
    print("=" * 60)
    results = [
        test_residual_momentum(),
        test_compute_sue(),
        test_quarterly_flow_filters_ytd(),
        test_lane_predicates(),
        test_signal_lane_bonus(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

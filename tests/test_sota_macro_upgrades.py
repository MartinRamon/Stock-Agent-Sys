"""
Tests deterministicos (offline, sin red ni API keys) de las mejoras R1-R9
(Autopsia Run #2 + Macro Nov 2026 + Estado del Arte Multi-Agente):

  1. R1a: is_operating_equity rechaza CEFs (EVT), BDCs (FSK, MFIC), ETFs y SPACs
          y acepta acciones operativas (incluso fintech como SOFI/LMND/HOOD).
  2. R1b: select_tickers_for_fundamental limita plazas reservadas (max 4) y
          exige suelo signal_lane_min_pre_score=3.5 (HFG.DE ya no es desplazada).
  3. R2:  compute_market_regime en 4 estados (risk_on_easing, selective_high_rates,
          vol_inflection, risk_off_stress) con ^TNX, ^IRX, HYG/IEF, VIX/VIX3M y
          rotacion sectorial ETF.
  4. R4:  parse_recent_sec_filings detecta 8-K (Items 1.01/3.01/4.02) y ofertas
          S-3/424B5 -> veto determinista en 3.01/4.02 y trim x0.5 en 424B5 activo.
  5. R5:  CriticAgent incluye las 6 puertas Red-Team, bear_arguments y contexto macro.
  6. R6:  _compute_cross_sectional_percentiles y _sector_context_for.
  7. R8+R9: Brier score, desglose por regimen macro, coste LLM acumulado y
            build_calibration_brief (memoria estadistica >= 25 picks).

Uso:
    python -m tests.test_sota_macro_upgrades
"""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_r1a_operating_equity_filter() -> bool:
    print("[1] R1a: filtro de vehiculos no operativos (EVT/FSK/MFIC/ETFs)...", end=" ")
    try:
        from collectors.stock_collector import is_operating_equity

        # Vehiculos no operativos -> False
        assert is_operating_equity({"quoteType": "ETF", "longName": "SPDR S&P 500"}, "SPY")[0] is False
        assert is_operating_equity(
            {"quoteType": "EQUITY", "sector": "Financial Services", "industry": "Asset Management",
             "longName": "Eaton Vance Tax-Advantaged Dividend Income Fund"}, "EVT"
        )[0] is False
        assert is_operating_equity(
            {"quoteType": "EQUITY", "sector": "Financial Services", "industry": "Asset Management",
             "longName": "FS KKR Capital Corp."}, "FSK"
        )[0] is False
        assert is_operating_equity(
            {"quoteType": "EQUITY", "sector": "Financial Services", "industry": "Specialty Finance",
             "longName": "MidCap Financial Investment Corporation"}, "MFIC"
        )[0] is False
        assert is_operating_equity(
            {"quoteType": "EQUITY", "sector": "Financial Services", "industry": "Shell Companies",
             "longName": "Acme Acquisition Corp."}, "ACME"
        )[0] is False
        assert is_operating_equity(
            {"quoteType": "EQUITY", "sector": "Real Estate", "industry": "REIT - Industrial",
             "longName": "Prologis Inc."}, "PLD"
        )[0] is False

        # Acciones operativas reales (incl. fintech) -> True
        for info, tk in [
            ({"quoteType": "EQUITY", "sector": "Financial Services", "industry": "Insurance - Property & Casualty", "longName": "Lemonade, Inc."}, "LMND"),
            ({"quoteType": "EQUITY", "sector": "Financial Services", "industry": "Credit Services", "longName": "SoFi Technologies, Inc."}, "SOFI"),
            ({"quoteType": "EQUITY", "sector": "Healthcare", "industry": "Biotechnology", "longName": "Tarsus Pharmaceuticals, Inc."}, "TARS"),
            ({"quoteType": "EQUITY", "sector": "Consumer Defensive", "industry": "Grocery Stores", "longName": "HelloFresh SE"}, "HFG.DE"),
            ({"quoteType": "EQUITY", "sector": "Communication Services", "industry": "Entertainment", "longName": "Netflix, Inc."}, "NFLX"),
        ]:
            ok, reason = is_operating_equity(info, tk)
            assert ok is True, (tk, reason)
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_r1b_funnel_slot_cap_preserves_top_technicals() -> bool:
    print("[2] R1b: cupo de carriles (max 4) + suelo 3.5 protege HFG.DE...", end=" ")
    try:
        from agents.supervisor_agent import select_tickers_for_fundamental

        # 6 tickers de carril de senal (2 con pre_score < 3.5 -> excluidos; 4 validos)
        fast = [
            {"ticker": "SIG_LOW1", "pre_score": 2.5, "from_signal_lane": True, "sentiment_data": {}},
            {"ticker": "SIG_LOW2", "pre_score": 3.0, "from_signal_lane": True, "sentiment_data": {}},
            {"ticker": "SIG1", "pre_score": 4.4, "from_signal_lane": True, "sentiment_data": {}},
            {"ticker": "SIG2", "pre_score": 4.2, "from_signal_lane": True, "sentiment_data": {}},
            {"ticker": "SIG3", "pre_score": 4.1, "from_signal_lane": True, "sentiment_data": {}},
            {"ticker": "SIG4", "pre_score": 4.0, "from_signal_lane": True, "sentiment_data": {}},
            {"ticker": "SIG5", "pre_score": 3.9, "from_signal_lane": True, "sentiment_data": {}},
            # Mejores setups tecnicos regulares (como HFG.DE y WEN en Run #2)
            {"ticker": "HFG.DE", "pre_score": 5.8, "from_signal_lane": False, "sentiment_data": {}},
            {"ticker": "WEN", "pre_score": 5.5, "from_signal_lane": False, "sentiment_data": {}},
            {"ticker": "REG3", "pre_score": 5.2, "from_signal_lane": False, "sentiment_data": {}},
            {"ticker": "REG4", "pre_score": 5.0, "from_signal_lane": False, "sentiment_data": {}},
            {"ticker": "REG5", "pre_score": 4.9, "from_signal_lane": False, "sentiment_data": {}},
            {"ticker": "REG6", "pre_score": 4.8, "from_signal_lane": False, "sentiment_data": {}},
        ]
        selected = select_tickers_for_fundamental(
            fast, {}, {
                "enabled": True, "top_k": 10, "min_pre_score": 4.5,
                "max_signal_lane_slots": 4, "signal_lane_min_pre_score": 3.5,
            },
        )
        assert len(selected) == 10, selected
        assert "HFG.DE" in selected and "WEN" in selected, selected
        assert "SIG_LOW1" not in selected and "SIG_LOW2" not in selected, selected
        assert "SIG5" not in selected, selected  # 5o carril por debajo de 4.5 queda fuera del cupo de 4
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_r2_four_state_macro_regime() -> bool:
    print("[3] R2: regimen macro 4 estados (10Y/3M, HYG/IEF, VIX/3M, sectores)...", end=" ")
    try:
        import numpy as np
        import pandas as pd
        from analysis.indicators import compute_market_regime, sector_to_etf

        idx = pd.date_range("2025-11-01", periods=220, freq="B")
        def _df(vals):
            s = pd.Series(vals, index=idx[:len(vals)])
            return pd.DataFrame({"Open": s, "High": s * 1.01, "Low": s * 0.99, "Close": s})

        # 1) vol_inflection: IWM debil (<EMA200), VIX cae -33% en 5d a 23.8, VIX/3M=1.00 (no backwardation)
        iwm_down = _df(290 - np.arange(220) * 0.08)
        vix_crush_vals = [36.0] * 25 + [34.0, 31.0, 28.0, 25.0, 23.8]
        vix3m_vals = [26.0] * 25 + [25.5, 25.0, 24.5, 24.0, 23.82]
        tnx_high = _df([4.94] * 70)
        irx = _df([4.15] * 70)
        hyg = _df(np.linspace(78.5, 76.6, 70))
        ief = _df(np.linspace(91.5, 91.7, 70))
        xlv_up = _df(np.linspace(170, 185, 70))
        xlk_dn = _df(np.linspace(190, 160, 70))

        reg_inf = compute_market_regime(
            iwm_down, _df(vix_crush_vals), "IWM",
            vix3m_df=_df(vix3m_vals), tnx_df=tnx_high, irx_df=irx,
            hyg_df=hyg, ief_df=ief, sector_dfs={"XLV": xlv_up, "XLK": xlk_dn},
        )
        assert reg_inf["detailed_regime"] == "vol_inflection", reg_inf
        assert reg_inf["high_rates"] is True and reg_inf["credit_stress"] is True
        assert reg_inf["yield_curve_10y_3m_pp"] == 0.79, reg_inf["yield_curve_10y_3m_pp"]
        assert any("XLV" in s for s in reg_inf["leading_sectors"]), reg_inf["leading_sectors"]
        assert any("XLK" in s for s in reg_inf["lagging_sectors"]), reg_inf["lagging_sectors"]

        # 2) selective_high_rates: IWM alcista pero 10Y=5.0%
        iwm_up = _df(200 + np.arange(220) * 0.25)
        reg_hr = compute_market_regime(
            iwm_up, _df([17.0] * 30), "IWM",
            tnx_df=_df([5.00] * 70), irx_df=irx,
        )
        assert reg_hr["detailed_regime"] == "selective_high_rates", reg_hr

        # 3) risk_on_easing: IWM alcista, VIX=15, 10Y=3.8%, credito sano
        reg_on = compute_market_regime(
            iwm_up, _df([15.0] * 30), "IWM",
            tnx_df=_df([3.80] * 70), irx_df=_df([3.50] * 70),
            hyg_df=_df(np.linspace(76.0, 79.0, 70)), ief_df=_df([91.0] * 70),
        )
        assert reg_on["detailed_regime"] == "risk_on_easing" and reg_on["quantitative_regime"] == "risk_on"

        # 4) risk_off_stress: VIX=32
        reg_off = compute_market_regime(iwm_down, _df([32.0] * 30), "IWM")
        assert reg_off["detailed_regime"] == "risk_off_stress" and reg_off["quantitative_regime"] == "risk_off"

        assert sector_to_etf("Healthcare", "Biotechnology") == "XBI"
        assert sector_to_etf("Technology", "Software") == "XLK"
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_r4_sec_8k_and_424b5_risk_integration() -> bool:
    print("[4] R4: parser SEC 8-K + S-3/424B5 -> veto 3.01/4.02 y trim 424B5...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management, enforce_hard_negative_veto
        from collectors.sec_collector import parse_recent_sec_filings

        now = datetime(2026, 11, 29, tzinfo=timezone.utc)
        recent = {
            "form": ["8-K", "424B5", "8-K", "10-Q"],
            "filingDate": ["2026-11-25", "2026-11-20", "2026-11-26", "2026-11-10"],
            "items": [["1.01", "5.02"], [], ["4.02"], []],
        }
        parsed = parse_recent_sec_filings(recent, now=now)
        assert len(parsed["recent_8k_events"]) == 2
        assert parsed["shelf_dilution_risk"] is True
        assert parsed["active_offering_424b5"] is True
        assert any("4.02" in f for f in parsed["critical_8k_flags"])

        # Veto determinista si 8-K tiene Item 4.02 (restatement)
        kept_v, adj_v = enforce_hard_negative_veto(
            [{"ticker": "RESTATE"}, {"ticker": "CLEAN"}],
            [
                {"ticker": "RESTATE", "sentiment_data": {}, "sec_filings": parsed},
                {"ticker": "CLEAN", "sentiment_data": {}, "sec_filings": {}},
            ],
        )
        assert [p["ticker"] for p in kept_v] == ["CLEAN"], (kept_v, adj_v)

        # Trim determinista x0.5 si active_offering_424b5=True
        risk_cfg = {
            "default_target_pct": [25, 80], "default_stop_pct": [-15, -25],
            "max_position_size_pct": 5.0, "risk_per_trade_pct": 0.30, "atr_stop_multiple": 3.0,
        }
        kept_r, adj_r = apply_risk_management(
            [
                {"ticker": "OFFER", "confidence": 0.85, "suggested_target_pct": 60.0},
                {"ticker": "CLEAN", "confidence": 0.85, "suggested_target_pct": 60.0},
            ],
            {}, risk_cfg,
            atr_map={"OFFER": 6.0, "CLEAN": 6.0},
            sec_filings_map={"OFFER": {"active_offering_424b5": True}},
        )
        by_tk = {p["ticker"]: p for p in kept_r}
        assert by_tk["OFFER"]["suggested_position_size_pct"] < by_tk["CLEAN"]["suggested_position_size_pct"]
        assert any("424B5" in a for a in adj_r), adj_r
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_r5_r6_critic_and_cross_sectional() -> bool:
    print("[5] R5+R6: Critic Red-Team 6 puertas + percentiles cross-sectional...", end=" ")
    try:
        from agents.critic_agent import SYSTEM_PROMPT as CRITIC_SYS
        from agents.supervisor_agent import _compute_cross_sectional_percentiles, _sector_context_for

        assert "bear_arguments" in CRITIC_SYS and "6 PUERTAS RED-TEAM" in CRITIC_SYS

        stocks = {
            "A": {"screener": {"momentum_score": 80, "volume_spike": 2.5}, "fundamentals": {"revenue_growth": 0.50}},
            "B": {"screener": {"momentum_score": 50, "volume_spike": 1.2}, "fundamentals": {"revenue_growth": 0.20}},
            "C": {"screener": {"momentum_score": 30, "volume_spike": 0.8}, "fundamentals": {"revenue_growth": 0.05}},
        }
        pcts = _compute_cross_sectional_percentiles(stocks)
        assert pcts["A"]["momentum_score_pctile"] == 100
        assert pcts["B"]["momentum_score_pctile"] == 50
        assert pcts["C"]["momentum_score_pctile"] == 0

        # Empates deben recibir el MISMO percentil promedio
        tied = {
            "X": {"screener": {"momentum_score": 50}, "fundamentals": {}},
            "Y": {"screener": {"momentum_score": 50}, "fundamentals": {}},
            "Z": {"screener": {"momentum_score": 90}, "fundamentals": {}},
        }
        tp = _compute_cross_sectional_percentiles(tied)
        assert tp["X"]["momentum_score_pctile"] == tp["Y"]["momentum_score_pctile"] == 25, tp

        ctx = _sector_context_for(
            {"sector": "Healthcare", "industry": "Biotechnology"},
            {"sector_rotation": {"XBI": {"sector": "Biotech", "return_1m_pct": 0.6, "return_3m_pct": -2.5, "trend": "leading"}}},
        )
        assert "XBI" in ctx and "leading" in ctx, ctx
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_r8_r9_calibration_brier_and_regime_breakdown() -> bool:
    print("[6] R8+R9: Brier score, desglose por regimen y memoria estadistica...", end=" ")
    try:
        import sqlalchemy
        from sqlalchemy.orm import sessionmaker
        from analysis import performance as perf
        from storage import db

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "cal.db")
            orig_eng, orig_sl, orig_p = db.engine, db.SessionLocal, db.DB_PATH
            eng = sqlalchemy.create_engine(f"sqlite:///{tmp_db}")
            db.DB_PATH, db.engine = tmp_db, eng
            db.SessionLocal = sessionmaker(bind=eng, expire_on_commit=False)
            try:
                db.init_db()
                with db.get_session() as s:
                    s.add(db.AgentRun(
                        run_id="r1", status="completed", macro_regime="risk_on_easing",
                        llm_calls=50, estimated_cost_usd=0.08,
                    ))
                    s.add(db.AgentRun(
                        run_id="r2", status="completed", macro_regime="risk_off_stress",
                        llm_calls=40, estimated_cost_usd=0.06,
                    ))
                    for i in range(15):
                        p = db.TopPick(
                            run_id="r1", ticker=f"W{i}", asset_type="stock", rank=1,
                            composite_score=8.0, confidence=0.80, entry_price=10.0,
                        )
                        s.add(p)
                        s.flush()
                        s.add(db.BacktestResult(
                            pick_id=p.id, ticker=p.ticker, horizon_days=30, days_elapsed=30,
                            entry_price=10.0, exit_price=12.0 if i < 10 else 8.5,
                            return_pct=20.0 if i < 10 else -15.0, alpha_pct=12.0 if i < 10 else -18.0,
                        ))
                    for i in range(12):
                        p = db.TopPick(
                            run_id="r2", ticker=f"L{i}", asset_type="stock", rank=1,
                            composite_score=6.5, confidence=0.75, entry_price=10.0,
                        )
                        s.add(p)
                        s.flush()
                        s.add(db.BacktestResult(
                            pick_id=p.id, ticker=p.ticker, horizon_days=30, days_elapsed=30,
                            entry_price=10.0, exit_price=11.0 if i < 4 else 8.0,
                            return_pct=10.0 if i < 4 else -20.0, alpha_pct=5.0 if i < 4 else -15.0,
                        ))

                brier = perf.compute_brier_score(30)
                assert brier is not None and brier["n"] == 27
                assert 0 < brier["brier_score"] < 0.5, brier
                assert brier["overconfidence_gap"] > 0.2, brier

                regs = perf.compute_regime_breakdown(30)
                by_reg = {r["regime"]: r for r in regs}
                assert by_reg["risk_on_easing"]["win_rate"] > by_reg["risk_off_stress"]["win_rate"]

                costs = perf.compute_llm_cost_summary()
                assert costs["runs"] == 2 and abs(costs["total_cost_usd"] - 0.14) < 1e-4

                brief = perf.build_calibration_brief(30, min_samples=25)
                assert brief is not None and "OVERCONFIDENCE" in brief and "risk_on_easing" in brief, brief
                # Con umbral alto (100) no emite nada -> evita sobreajuste con muestra corta
                assert perf.build_calibration_brief(30, min_samples=100) is None
            finally:
                db.engine, db.SessionLocal, db.DB_PATH = orig_eng, orig_sl, orig_p
                eng.dispose()
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_decree_fixes_dead_zone_plateau_and_weights() -> bool:
    print("[7] Eliminacion decretos: sin zona muerta ATR, meseta 52w-high, min_size y pesos por regimen...", end=" ")
    try:
        from agents.supervisor_agent import _resolve_stock_weights
        from analysis.risk_manager import apply_risk_management
        from screeners.stock_screener import _momentum_score

        # 1) Stop [-8, -25] elimina zona muerta para calidad con ATR=2.8%
        risk_cfg = {
            "default_target_pct": [25, 80],
            "default_stop_pct": [-8, -25],
            "max_position_size_pct": 5.0,
            "min_position_size_pct": 0.5,
            "risk_per_trade_pct": 0.40,
            "atr_stop_multiple": 3.0,
            "atr_target_cap_enabled": True,
        }
        kept, adj = apply_risk_management(
            [{"ticker": "QUAL", "confidence": 0.80, "time_horizon": "weeks", "suggested_target_pct": 28.0}],
            {"QUAL": "Healthcare"}, risk_cfg, atr_map={"QUAL": 2.8},
        )
        assert len(kept) == 1, adj
        assert kept[0]["suggested_stoploss_pct"] == -8.4, kept[0]
        assert kept[0]["asymmetry_ratio"] >= 3.0, kept[0]
        assert kept[0]["suggested_position_size_pct"] >= 3.5, kept[0]

        # 2) min_position_size_pct descarta micro-posiciones tras trims apilados
        kept_micro, adj_micro = apply_risk_management(
            [{"ticker": "MICRO", "confidence": 0.70, "time_horizon": "weeks",
              "suggested_target_pct": 70.0, "_critique": "trim"}],
            {}, risk_cfg,
            atr_map={"MICRO": 8.0},  # stop -24% -> base size 1.67% -> trim 0.83% -> earnings 0.42% < 0.5% -> fuera!
            catalysts_map={"MICRO": {"binary_earnings_risk": True, "earnings": {"days_to": 2}}},
        )
        assert kept_micro == [], kept_micro
        assert any("minimo operable" in a for a in adj_micro), adj_micro

        # 3) Meseta _momentum_score: 52w-high (position~0.88) y ganador +50% 1m NO sacan 0
        near_high = {
            "return_1mo": 50.0, "return_3mo": 80.0, "volume_spike": 2.0,
            "pct_from_52w_high": -8.0, "pct_from_52w_low": 60.0, "rsi_14": 62.0,
        }
        sc = _momentum_score(near_high, ["near_52w_high", "ret_1mo>=5%"])
        assert sc >= 60.0, sc

        # 4) Pesos adaptativos al regimen macro
        from agents import supervisor_agent as sup
        wl = {
            "analysis": {
                "weights": {"technical": 0.50, "fundamental": 0.20, "sentiment": 0.30},
                "weights_defensive": {"technical": 0.35, "fundamental": 0.40, "sentiment": 0.25},
            }
        }
        orig_gaw = sup.get_active_weights
        sup.get_active_weights = lambda at: {"technical": 0.50, "fundamental": 0.20, "sentiment": 0.30, "_source": "default_hardcoded"}
        try:
            w_on = sup._resolve_stock_weights(wl, "r", {"detailed_regime": "risk_on_easing"})
            w_def = sup._resolve_stock_weights(wl, "r", {"detailed_regime": "selective_high_rates"})
        finally:
            sup.get_active_weights = orig_gaw
        assert w_on["technical"] == 0.50 and w_def["fundamental"] == 0.40, (w_on, w_def)
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" SOTA & Macro Upgrades Tests (R1-R9, offline)")
    print("=" * 60)
    results = [
        test_r1a_operating_equity_filter(),
        test_r1b_funnel_slot_cap_preserves_top_technicals(),
        test_r2_four_state_macro_regime(),
        test_r4_sec_8k_and_424b5_risk_integration(),
        test_r5_r6_critic_and_cross_sectional(),
        test_r8_r9_calibration_brier_and_regime_breakdown(),
        test_decree_fixes_dead_zone_plateau_and_weights(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

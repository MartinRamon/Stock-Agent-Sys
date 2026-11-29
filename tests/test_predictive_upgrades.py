"""
Tests deterministicos (offline, sin red ni API keys) de las mejoras de calidad
predictiva P1-P7:

  1. P1: Preservacion de carriles ortogonales (from_signal_lane pasa el embudo
     2-etapas sin ser expulsado por pre_score tecnico, salvo negativo duro).
  2. P2: compute_cash_runway determinista (cash_flow_positive / strong / adequate
     / tight / critical / fallback a operating_cashflow).
  3. P3: Cobertura de noticias fallback yfinance + separacion earnings recent
     (PEAD +12) vs upcoming 0..5d (binary_earnings_risk=True + trim en riesgo).
  4. P4: Regimen cuantitativo IWM + VIX (risk_on / mixed / risk_off) + cap de
     exposicion bruta en risk_off.
  5. P5: Frescura PEAD y std historica en _compute_sue + guardia FINRA dtc=999.99.
  6. P6: Liquidez por volumen en dolares + OBV/VWAP/avg_dollar_volume_20d +
     etiqueta benchmark_label='iwm'.
  7. P7: Techo realista de target ligado a ATR% por horizonte en risk_manager.

Uso:
    python -m tests.test_predictive_upgrades
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p1_signal_lane_funnel_priority() -> bool:
    print("[1] P1: carriles ortogonales no expulsados por embudo tecnico...", end=" ")
    try:
        from agents.supervisor_agent import select_tickers_for_fundamental

        # 12 acciones de momentum puro con pre_score alto
        fast = [
            {
                "ticker": f"MOM{i}",
                "pre_score": 8.5 - i * 0.1,
                "from_signal_lane": False,
                "sentiment_data": {"hard_negative_events": []},
            }
            for i in range(12)
        ]
        # Accion rescatada por insider_cluster con tecnico mediocre (pre_score=4.2 < 4.5)
        fast.append({
            "ticker": "INSIDER1",
            "pre_score": 4.2,
            "from_signal_lane": True,
            "sentiment_data": {"hard_negative_events": []},
        })
        # Accion de carril con negativo duro confirmado -> SIGUE excluida
        fast.append({
            "ticker": "INSIDER_DIL",
            "pre_score": 7.0,
            "from_signal_lane": True,
            "sentiment_data": {"hard_negative_events": [
                {"type": "dilution", "evidence": "Secondary offering priced", "confirmed": True}
            ]},
        })

        selected = select_tickers_for_fundamental(
            fast, catalysts={}, funnel_cfg={"enabled": True, "top_k": 10, "min_pre_score": 4.5},
        )
        assert len(selected) == 10, selected
        assert "INSIDER1" in selected, selected
        assert "INSIDER_DIL" not in selected, selected
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p2_cash_runway() -> bool:
    print("[2] P2: compute_cash_runway determinista...", end=" ")
    try:
        from collectors.stock_collector import compute_cash_runway

        assert compute_cash_runway(100e6, 20e6) == (None, "cash_flow_positive")
        assert compute_cash_runway(300e6, -120e6) == (30.0, "strong")
        assert compute_cash_runway(150e6, -120e6) == (15.0, "adequate")
        assert compute_cash_runway(80e6, -120e6) == (8.0, "tight")
        assert compute_cash_runway(30e6, -120e6) == (3.0, "critical")
        # Fallback a operating_cashflow si free_cashflow es None
        assert compute_cash_runway(120e6, None, -60e6) == (24.0, "strong")
        assert compute_cash_runway(None, -50e6) == (None, None)
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p3_news_fallback_and_earnings_split() -> bool:
    print("[3] P3: fallback yfinance news + earnings recent vs upcoming...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management
        from collectors import news_collector as nc
        from screeners.catalyst_screener import merge_catalysts

        # 1) Fallback yfinance cubre tickers fuera de cuota NewsAPI
        orig_na = nc.fetch_newsapi
        orig_rss = nc.fetch_rss_feeds
        orig_yf = nc.fetch_yfinance_news
        nc.fetch_newsapi = lambda q, days_back=2: []
        nc.fetch_rss_feeds = lambda: []
        nc.fetch_yfinance_news = lambda t, max_items=8: [
            {"title": f"{t} announces $40M secondary offering", "description": "", "source": "PR Newswire", "url": f"https://ex.com/{t}"}
        ]
        try:
            res = nc.fetch_all_news(["AAA", "BBB", "CCC"], max_ticker_queries=1)
        finally:
            nc.fetch_newsapi, nc.fetch_rss_feeds, nc.fetch_yfinance_news = orig_na, orig_rss, orig_yf
        assert set(res["ticker_specific"].keys()) == {"AAA", "BBB", "CCC"}, res
        assert len(res["ticker_specific"]["CCC"]) == 1

        # 2) Separacion earnings recent (PEAD) vs upcoming (riesgo binario)
        cats = merge_catalysts(
            earnings={
                "PEAD": {"earnings_date": "2026-11-25", "days_to": -3, "context": "recent"},
                "BIN":  {"earnings_date": "2026-11-30", "days_to": 2, "context": "upcoming"},
            },
            news={},
        )
        assert cats["PEAD"]["priority_boost"] == 12 and cats["PEAD"]["binary_earnings_risk"] is False
        assert cats["BIN"]["priority_boost"] == 2 and cats["BIN"]["binary_earnings_risk"] is True

        # 3) risk_manager aplica trim automatico a BIN
        picks = [
            {"ticker": "PEAD", "confidence": 0.8, "suggested_target_pct": 60.0},
            {"ticker": "BIN", "confidence": 0.8, "suggested_target_pct": 60.0},
        ]
        risk_cfg = {
            "default_target_pct": [25, 80],
            "default_stop_pct": [-15, -25],
            "max_position_size_pct": 5.0,
            "risk_per_trade_pct": 0.30,
            "atr_stop_multiple": 3.0,
            "earnings_binary_trim_factor": 0.5,
        }
        kept, adj = apply_risk_management(
            picks, {}, risk_cfg, atr_map={"PEAD": 6.0, "BIN": 6.0}, catalysts_map=cats,
        )
        by_tk = {p["ticker"]: p for p in kept}
        assert by_tk["BIN"]["suggested_position_size_pct"] < by_tk["PEAD"]["suggested_position_size_pct"]
        assert any("riesgo binario" in a for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p4_quantitative_market_regime() -> bool:
    print("[4] P4: regimen cuantitativo IWM+VIX + cap risk_off...", end=" ")
    try:
        import numpy as np
        import pandas as pd
        from analysis.indicators import compute_market_regime
        from analysis.risk_manager import apply_risk_management

        idx = pd.date_range("2025-11-01", periods=220, freq="B")
        # Mercado alcista (risk_on)
        up = pd.Series(180 + np.arange(220) * 0.25, index=idx)
        df_up = pd.DataFrame({"Open": up, "High": up * 1.01, "Low": up * 0.99, "Close": up})
        vix_low = pd.DataFrame({"Close": pd.Series([16.0] * 30, index=idx[-30:])})
        reg_on = compute_market_regime(df_up, vix_low, benchmark_name="IWM")
        assert reg_on["quantitative_regime"] == "risk_on", reg_on

        # Mercado bajista (risk_off)
        down = pd.Series(240 - np.arange(220) * 0.30, index=idx)
        df_down = pd.DataFrame({"Open": down, "High": down * 1.01, "Low": down * 0.99, "Close": down})
        vix_high = pd.DataFrame({"Close": pd.Series([31.0] * 30, index=idx[-30:])})
        reg_off = compute_market_regime(df_down, vix_high, benchmark_name="IWM")
        assert reg_off["quantitative_regime"] == "risk_off", reg_off

        # risk_off recorta exposicion bruta a risk_off_max_gross_pct (ej. 10%)
        picks = [
            {"ticker": f"S{i}", "confidence": 0.9, "suggested_target_pct": 60.0}
            for i in range(6)
        ]
        risk_cfg = {
            "default_target_pct": [25, 80],
            "default_stop_pct": [-15, -25],
            "max_position_size_pct": 5.0,
            "risk_per_trade_pct": 0.60,  # ~3.3% por pick -> ~20% bruto
            "atr_stop_multiple": 3.0,
            "risk_off_max_gross_pct": 10.0,
        }
        kept, adj = apply_risk_management(
            picks, {}, risk_cfg,
            atr_map={f"S{i}": 6.0 for i in range(6)},
            market_regime=reg_off,
        )
        gross = sum(p["suggested_position_size_pct"] for p in kept)
        assert gross <= 10.05, gross
        assert any("risk_off" in a for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p5_sue_freshness_and_finra_guard() -> bool:
    print("[5] P5: frescura SUE + std historica + guardia FINRA 999.99...", end=" ")
    try:
        from collectors.sec_collector import _compute_sue
        from screeners.stock_screener import _is_squeeze_setup

        by_q = {
            (2024, "Q1"): 10, (2024, "Q2"): 11, (2024, "Q3"): 10, (2024, "Q4"): 12,
            (2025, "Q1"): 11, (2025, "Q2"): 13, (2025, "Q3"): 11, (2025, "Q4"): 14,
            (2026, "Q1"): 12, (2026, "Q2"): 15, (2026, "Q3"): 25,
        }
        now = datetime(2026, 11, 28, tzinfo=timezone.utc)
        # Dato reciente (hace 30 dias) -> SUE valido y alto
        sue_fresh = _compute_sue(by_q, latest_end="2026-10-28", max_age_days=120, now=now)
        assert sue_fresh is not None and sue_fresh > 3.0, sue_fresh
        # Dato caducado (hace 250 dias) -> None (PEAD expirado)
        sue_stale = _compute_sue(by_q, latest_end="2026-03-01", max_age_days=120, now=now)
        assert sue_stale is None, sue_stale

        # Guardia FINRA: dtc=999.99 o avg_daily_volume=0 -> descartados
        cfg = {"min_days_to_cover": 5.0, "min_si_change_pct": 5.0}
        assert _is_squeeze_setup({"short_ratio": 999.99, "change_pct": 20.0, "avg_daily_volume": 0}, cfg) is None
        assert _is_squeeze_setup({"short_ratio": 12.0, "change_pct": 20.0, "avg_daily_volume": 0}, cfg) is None
        assert _is_squeeze_setup({"short_ratio": 8.0, "change_pct": 15.0, "avg_daily_volume": 500_000}, cfg) is not None
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p6_dollar_volume_and_obv_iwm() -> bool:
    print("[6] P6: liquidez en USD + OBV/VWAP + etiqueta IWM...", end=" ")
    try:
        import numpy as np
        import pandas as pd
        from analysis.indicators import calculate_indicators
        from screeners.stock_screener import _compute_screen_data

        n = 120
        idx = pd.date_range("2026-06-01", periods=n, freq="B")
        close = pd.Series(25.0 + np.arange(n) * 0.1, index=idx)
        df = pd.DataFrame({
            "Open": close * 0.99,
            "High": close * 1.02,
            "Low": close * 0.98,
            "Close": close,
            "Volume": pd.Series([400_000] * n, index=idx),
        })
        bench = pd.DataFrame({
            "Open": close * 0.99, "High": close * 1.01, "Low": close * 0.99,
            "Close": pd.Series(200.0 + np.arange(n) * 0.05, index=idx),
            "Volume": pd.Series([10_000_000] * n, index=idx),
        })

        scr = _compute_screen_data(df, market_cap=5e8)
        assert scr is not None and scr["avg_dollar_volume"] > 10_000_000, scr

        ind = calculate_indicators(df, benchmark_df=bench, benchmark_label="iwm")
        assert ind is not None
        assert "obv_trend_20d" in ind and ind["obv_trend_20d"] == "accumulating", ind
        assert "avg_dollar_volume_20d" in ind and ind["avg_dollar_volume_20d"] > 10_000_000
        assert "pct_from_vwap" in ind
        assert "beta_vs_iwm" in ind and "rel_strength_vs_iwm_pct" in ind
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p7_atr_target_ceiling() -> bool:
    print("[7] P7: techo de target por ATR descarta asimetrias irreales...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        risk_cfg = {
            "default_target_pct": [25, 80],
            "default_stop_pct": [-15, -25],
            "max_position_size_pct": 5.0,
            "risk_per_trade_pct": 0.30,
            "atr_stop_multiple": 3.0,
            "atr_target_cap_enabled": True,
        }
        # Valor tranquilo (ATR=2%) con target inflado (+75% en weeks):
        # techo = 12 * 2% = 24%, stop = -15% -> asym = 24/15 = 1.6 < 2.5 -> DESCARTADO
        picks = [
            {"ticker": "CALM", "confidence": 0.85, "time_horizon": "weeks", "suggested_target_pct": 75.0},
            {"ticker": "ACTIVE", "confidence": 0.85, "time_horizon": "weeks", "suggested_target_pct": 60.0},
        ]
        kept, adj = apply_risk_management(
            picks, {}, risk_cfg, atr_map={"CALM": 2.0, "ACTIVE": 6.0},
        )
        assert [p["ticker"] for p in kept] == ["ACTIVE"], (kept, adj)
        assert any("CALM" in a and "techo" in a for a in adj), adj
        assert any("CALM" in a and "DESCARTADO" in a for a in adj), adj
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p8_direct_openai_mode_and_fallback() -> bool:
    print("[8] Direct OpenAI SDK (max_completion_tokens + fallback nativo)...", end=" ")
    try:
        import json
        from types import SimpleNamespace
        from agents import base_agent

        ag = base_agent.BaseAgent("FundamentalAgent", "mid-agent", "sys")
        kw = ag._build_kwargs(
            "openai/gpt-6.2-sol", "openai/gpt-6.2-sol", "hi", 0.1, 4096, None,
            json_mode=True, is_direct=True,
        )
        assert kw["model"] == "gpt-6.2-sol", kw
        assert "max_completion_tokens" in kw and "max_tokens" not in kw, kw
        assert kw["max_completion_tokens"] == 4096
        assert "temperature" not in kw
        assert kw["reasoning_effort"] == "low"

        # Simular fallo del primario gpt-6.2-sol -> cae automaticamente a gpt-6.1-terra
        attempted: list[str] = []

        class _FailPrimaryCompletions:
            def create(self, **kwargs):
                attempted.append(kwargs["model"])
                if kwargs["model"] == "gpt-6.2-sol":
                    raise RuntimeError("primary unavailable")
                return SimpleNamespace(
                    model="gpt-6.1-terra",
                    usage=SimpleNamespace(
                        prompt_tokens=100, completion_tokens=50,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
                    ),
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"score": 7})))],
                )

        orig_get_direct = base_agent._get_direct_client
        orig_use_proxy = base_agent.LITELLM_USE_PROXY
        base_agent._get_direct_client = lambda: SimpleNamespace(
            chat=SimpleNamespace(completions=_FailPrimaryCompletions())
        )
        base_agent.LITELLM_USE_PROXY = False
        base_agent.COST_TRACKER.reset()
        try:
            out = ag.call_with_json_output("test")
        finally:
            base_agent._get_direct_client = orig_get_direct
            base_agent.LITELLM_USE_PROXY = orig_use_proxy

        assert attempted == ["gpt-6.2-sol", "gpt-6.1-terra"], attempted
        assert out == {"score": 7}, out
        assert len(base_agent.COST_TRACKER.summary()["fallbacks"]) == 1
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p9_residual_respects_exclusions() -> bool:
    print("[9] residual_momentum respeta exclude (no cuchillos cayendo > -35%)...", end=" ")
    try:
        from screeners import stock_screener as ss

        # Simular un crash de -45% en 1mo con residual_momentum alto: debe excluirse
        crash_data = {
            "price": 10.0, "avg_volume": 1_000_000, "avg_dollar_volume": 10_000_000,
            "volume_today": 1_200_000, "return_1mo": -45.0, "return_3mo": -30.0,
            "volume_spike": 1.2, "rsi_14": 26.0, "pct_from_52w_high": -65.0,
            "pct_from_52w_low": 5.0, "market_cap": 1e9, "residual_momentum": 32.0,
            "sector": "Tech", "name": "CRASH",
        }
        orig_fetch = ss._fetch_screen_data
        ss._fetch_screen_data = lambda t, period="1y", bench_close=None: crash_data
        try:
            res = ss.screen_stocks(
                ["CRASH"],
                {
                    "min_market_cap": 100_000_000,
                    "max_market_cap": 5_000_000_000,
                    "min_avg_volume": 100_000,
                    "min_avg_dollar_volume": 3_000_000,
                    "min_price": 2.0,
                    "any_of": [{"min_return_1mo": 5.0}],
                    "exclude": [{"max_price_drop_1mo": -35.0}, {"max_rsi_14": 85}],
                    "discovery_lanes": {"residual_momentum": {"enabled": True, "min_pct": 10.0}},
                },
                enrich_meta=False,
            )
        finally:
            ss._fetch_screen_data = orig_fetch
        assert res == [], res
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p10_sector_cap_two_sectors_no_collapse() -> bool:
    print("[10] Sector cap con 2 sectores no colapsa position size a 0%...", end=" ")
    try:
        from analysis.risk_manager import apply_risk_management

        risk_cfg = {
            "default_target_pct": [25, 80],
            "default_stop_pct": [-15, -25],
            "max_position_size_pct": 5.0,
            "risk_per_trade_pct": 0.25,
            "atr_stop_multiple": 3.0,
            "max_sector_exposure_pct": 40.0,
        }
        picks = [
            {"ticker": "LMND", "confidence": 0.76, "suggested_target_pct": 55.0},
            {"ticker": "HFG.DE", "confidence": 0.76, "suggested_target_pct": 55.0, "_critique": "trim"},
        ]
        kept, _ = apply_risk_management(
            picks,
            {"LMND": "Financial Services", "HFG.DE": "Consumer Defensive"},
            risk_cfg,
            atr_map={"LMND": 7.1, "HFG.DE": 5.0},
        )
        assert len(kept) == 2
        # Antes el bucle colapsaba ambos a 0.02% y 0.01%; ahora se equilibran ~0.83% cada uno
        for p in kept:
            assert p["suggested_position_size_pct"] >= 0.75, kept
        print(f"OK ({[(p['ticker'], p['suggested_position_size_pct']) for p in kept]})")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_p11_send_email_script() -> bool:
    print("[11] scripts/send_email.py (asunto, HTML, adjunto, App Password sin espacios)...", end=" ")
    try:
        import json
        import os
        import tempfile
        from pathlib import Path
        from scripts import send_email

        with tempfile.TemporaryDirectory() as tmpdir:
            rep_dir = Path(tmpdir)
            md_p = rep_dir / "2026-11-29_1735_analysis.md"
            html_p = rep_dir / "2026-11-29_1735_analysis.html"
            json_p = rep_dir / "2026-11-29_1735_analysis_synthesis.json"
            md_p.write_text("# Informe\nResumen de prueba.", encoding="utf-8")
            html_p.write_text("<html><body><h1>Informe</h1></body></html>", encoding="utf-8")
            json_p.write_text(json.dumps({
                "synthesis": {
                    "macro_regime": "risk_off",
                    "top_picks": [{"ticker": "LMND"}, {"ticker": "TARS"}],
                    "_cost_summary": {"estimated_cost_usd": 0.0838},
                }
            }), encoding="utf-8")

            # 1) Sin GMAIL_APP_PASSWORD -> no falla, devuelve False
            orig_pw = os.environ.pop("GMAIL_APP_PASSWORD", None)
            try:
                assert send_email.send_report_email(mode="run", reports_dir=str(rep_dir)) is False
            finally:
                if orig_pw is not None:
                    os.environ["GMAIL_APP_PASSWORD"] = orig_pw

            # 2) Con App Password con espacios -> los limpia y envia multipart con adjunto
            sent: dict = {}

            class _FakeSMTP:
                def __init__(self, host, port, timeout=30):
                    sent["host"] = (host, port)
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False
                def login(self, user, pw):
                    sent["login"] = (user, pw)
                def send_message(self, msg):
                    sent["msg"] = msg

            orig_smtp = send_email.smtplib.SMTP_SSL
            send_email.smtplib.SMTP_SSL = _FakeSMTP
            os.environ["GMAIL_APP_PASSWORD"] = "abcd efgh ijkl mnop"
            os.environ["RUN_URL"] = "https://github.com/MartinRamon/Stock-Agent-Sys/actions/runs/1"
            try:
                ok = send_email.send_report_email(mode="run", reports_dir=str(rep_dir))
            finally:
                send_email.smtplib.SMTP_SSL = orig_smtp
                os.environ.pop("GMAIL_APP_PASSWORD", None)
                os.environ.pop("RUN_URL", None)

            assert ok is True
            assert sent["host"] == ("smtp.gmail.com", 465)
            assert sent["login"] == ("martinramonpardo1@gmail.com", "abcdefghijklmnop")
            msg = sent["msg"]
            assert msg["To"] == "martinramonpardo1@gmail.com"
            assert "RISK_OFF" in msg["Subject"] and "2 ideas" in msg["Subject"] and "$0.084" in msg["Subject"], msg["Subject"]
            attachments = list(msg.iter_attachments())
            assert len(attachments) == 1 and attachments[0].get_filename().endswith(".html")
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Predictive-Quality & Production Upgrades Tests (offline)")
    print("=" * 60)
    results = [
        test_p1_signal_lane_funnel_priority(),
        test_p2_cash_runway(),
        test_p3_news_fallback_and_earnings_split(),
        test_p4_quantitative_market_regime(),
        test_p5_sue_freshness_and_finra_guard(),
        test_p6_dollar_volume_and_obv_iwm(),
        test_p7_atr_target_ceiling(),
        test_p8_direct_openai_mode_and_fallback(),
        test_p9_residual_respects_exclusions(),
        test_p10_sector_cap_two_sectors_no_collapse(),
        test_p11_send_email_script(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Tests deterministicos (offline, sin red ni API keys reales) de la arquitectura
optimizada 100% OpenAI + solo stocks:

  1. Configuracion litellm_config.yaml: 100% OpenAI, escenario balanceado
     (gpt-6-luna, gpt-6.2-sol, gpt-6.1-terra), reasoning_effort correcto,
     sin temperature en modelos reasoning, fallbacks OpenAI economicos.
  2. BaseAgent: reglas de sampling (_allows_sampling), max_retries=0 en SDK,
     response_format json_object y RunCostTracker (tokens + cached + reasoning
     + USD + deteccion de fallback silencioso).
  3. Compactacion JSON sin None en TechnicalAgent y FundamentalAgent.
  4. Embudo 2-etapas para FundamentalAgent (select_tickers_for_fundamental):
     excluye negativos duros, filtra pre_score bajo y corta en top_k.
  5. Poda previa a SynthesisAgent (prune_analyses_for_synthesis) + hidratacion
     determinista (hydrate_picks_from_analyses).
  6. Pre-critique gate: enforce_pick_integrity y enforce_hard_negative_veto
     corren ANTES de CriticAgent (el critico nunca gasta tokens en vetados).
  7. Integracion end-to-end del grafo LangGraph (mocked collectors + mocked
     OpenAI) verificando: 0 crypto, embudo top-K, poda de sintesis, pre-critique
     gate, generacion MD/HTML/JSON y persistencia de costes + tolerancia a filas
     historicas `crypto` en SQLite.

Uso:
    python -m tests.test_efficiency_and_openai
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_litellm_config_100pct_openai() -> bool:
    print("[1] litellm_config.yaml: 100% OpenAI balanceado...", end=" ")
    try:
        import yaml

        cfg = yaml.safe_load((ROOT / "config/litellm_config.yaml").read_text(encoding="utf-8"))
        by_name = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}

        assert by_name["fast-agent"]["model"] == "openai/gpt-6-luna"
        assert by_name["fast-agent"]["reasoning_effort"] == "none"
        assert by_name["mid-agent"]["model"] == "openai/gpt-6.2-sol"
        assert by_name["mid-agent"]["reasoning_effort"] == "low"
        assert "temperature" not in by_name["mid-agent"]
        assert by_name["synthesis-agent"]["model"] == "openai/gpt-6.2-sol"
        assert by_name["synthesis-agent"]["reasoning_effort"] == "medium"
        assert "temperature" not in by_name["synthesis-agent"]
        assert by_name["critic-agent"]["model"] == "openai/gpt-6.1-terra"
        assert by_name["critic-agent"]["reasoning_effort"] == "low"
        assert "temperature" not in by_name["critic-agent"]

        # Todos los modelos (primarios + fallbacks) deben ser OpenAI
        for name, params in by_name.items():
            assert params["model"].startswith("openai/"), (name, params["model"])
            assert params["api_key"] == "os.environ/OPENAI_API_KEY", (name, params["api_key"])

        assert cfg["litellm_settings"]["num_retries"] <= 2
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_watchlist_stocks_only() -> bool:
    print("[2] watchlist.yaml: solo stocks + embudo fundamental...", end=" ")
    try:
        import yaml

        wl = yaml.safe_load((ROOT / "config/watchlist.yaml").read_text(encoding="utf-8"))
        assert "crypto_screener" not in wl
        assert "weights_crypto" not in wl.get("analysis", {})
        assert "slippage_bps_crypto" not in wl.get("backtesting", {})
        funnel = wl["analysis"]["fundamental_funnel"]
        assert funnel["enabled"] is True and funnel["top_k"] == 10
        assert wl["analysis"]["synthesis_max_assets"] == 15
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_base_agent_sampling_and_cost_tracker() -> bool:
    print("[3] BaseAgent sampling, json_mode y RunCostTracker...", end=" ")
    try:
        from agents.base_agent import (
            BaseAgent,
            RunCostTracker,
            _allows_sampling,
            compact_json_no_nulls,
            estimate_call_cost_usd,
        )

        # Sampling rules para GPT-6
        assert _allows_sampling("openai/gpt-6-luna", "none") is True
        assert _allows_sampling("openai/gpt-6-luna", "low") is False
        assert _allows_sampling("openai/gpt-6.1-terra", "none") is True
        assert _allows_sampling("openai/gpt-6.1-terra", "low") is False
        assert _allows_sampling("openai/gpt-6.2-sol", "low") is False
        assert _allows_sampling("openai/gpt-6.2-sol", "medium") is False

        # _build_kwargs respeta response_format, reasoning_effort y sampling
        ag_fast = BaseAgent("Tech", "fast-agent", "sys")
        kw_fast = ag_fast._build_kwargs(
            "fast-agent", "openai/gpt-6-luna", "hi", 0.1, 1024, None, json_mode=True,
        )
        assert kw_fast["reasoning_effort"] == "none"
        assert kw_fast["temperature"] == 0.1
        assert kw_fast["response_format"] == {"type": "json_object"}

        ag_sol = BaseAgent("Synth", "synthesis-agent", "sys")
        kw_sol = ag_sol._build_kwargs(
            "synthesis-agent", "openai/gpt-6.2-sol", "hi", 0.1, 8192, None, json_mode=True,
        )
        assert kw_sol["reasoning_effort"] == "medium"
        assert "temperature" not in kw_sol
        assert kw_sol["response_format"] == {"type": "json_object"}

        # Compact JSON sin nulls
        cj = compact_json_no_nulls({"a": 1, "b": None, "nested": {"x": 2, "y": None}})
        assert cj == '{"a":1,"nested":{"x":2}}', cj

        # Coste USD exacto (gpt-6.2-sol: $2 in, $0.10 cached, $10 out)
        # 500 uncached + 500 cached + 1000 out = (500*2 + 500*0.1 + 1000*10)/1e6 = 0.01105
        c = estimate_call_cost_usd("gpt-6.2-sol", prompt_tokens=1000, completion_tokens=1000, cached_tokens=500)
        assert abs(c - 0.01105) < 1e-8, c

        tracker = RunCostTracker()
        tracker.record("SynthesisAgent", "synthesis-agent", "gpt-6.2-sol", {
            "prompt_tokens": 1000, "cached_tokens": 500,
            "completion_tokens": 1000, "reasoning_tokens": 400,
        })
        tracker.record("CriticAgent", "critic-agent", "gpt-5.4-mini", {
            "prompt_tokens": 2000, "cached_tokens": 0,
            "completion_tokens": 500, "reasoning_tokens": 100,
        })
        s = tracker.summary()
        assert s["llm_calls"] == 2
        assert s["cached_tokens"] == 500
        assert s["reasoning_tokens"] == 500
        assert len(s["fallbacks"]) == 1 and s["fallbacks"][0]["actual"] == "gpt-5.4-mini"
        assert s["estimated_cost_usd"] > 0
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_two_stage_fundamental_funnel() -> bool:
    print("[4] Embudo 2-etapas para FundamentalAgent...", end=" ")
    try:
        from agents.supervisor_agent import select_tickers_for_fundamental

        fast = [
            {"ticker": f"TOP{i}", "pre_score": 8.0 - i * 0.1, "sentiment_data": {"hard_negative_events": []}}
            for i in range(15)
        ]
        # Activo con pre_score alto pero dilucion confirmada -> excluido del embudo
        fast.append({
            "ticker": "DILUTED",
            "pre_score": 9.5,
            "sentiment_data": {
                "hard_negative_events": [
                    {"type": "dilution", "evidence": "DILUTED announces secondary offering", "confirmed": True}
                ]
            },
        })
        # Activo con pre_score bajo -> excluido
        fast.append({"ticker": "WEAK", "pre_score": 3.2, "sentiment_data": {"hard_negative_events": []}})

        selected = select_tickers_for_fundamental(
            fast, catalysts={}, funnel_cfg={"enabled": True, "top_k": 10, "min_pre_score": 4.5},
        )
        assert len(selected) == 10, selected
        assert "DILUTED" not in selected
        assert "WEAK" not in selected
        assert selected[0] == "TOP0"
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_synthesis_pruning_and_hydration() -> bool:
    print("[5] Poda previa a Synthesis + hidratacion determinista...", end=" ")
    try:
        from agents.synthesis_agent import prune_analyses_for_synthesis
        from analysis.risk_manager import hydrate_picks_from_analyses

        analyses = [
            {"ticker": "ERR", "composite_score": 9.0, "_error": "all_agents_failed"},
            {"ticker": "LOW", "composite_score": 4.2, "sentiment_data": {}},
            {
                "ticker": "FRAUD",
                "composite_score": 8.8,
                "sentiment_data": {"hard_negative_events": [
                    {"type": "sec_investigation", "evidence": "SEC probes FRAUD", "confirmed": True}
                ]},
            },
            *[
                {
                    "ticker": f"STK{i}",
                    "name": f"Stock {i}",
                    "composite_score": 6.0 + i * 0.1,
                    "technical_score": 7,
                    "fundamental_score": 7 if i >= 5 else None,
                    "sentiment_score": 6,
                    "confidence": 0.7,
                    "sentiment_data": {},
                }
                for i in range(18)
            ],
        ]
        eligible, pruned = prune_analyses_for_synthesis(analyses, max_assets=10, min_composite=5.0)
        tickers = [a["ticker"] for a in eligible]
        assert len(eligible) == 10, len(eligible)
        assert "ERR" not in tickers and "LOW" not in tickers and "FRAUD" not in tickers
        # Los que pasaron Fundamental (i>=5) deben priorizarse sobre los sin Fundamental
        assert all(a["fundamental_score"] is not None for a in eligible), tickers
        assert len(pruned) >= 11

        # Hidratacion rellena scores que Synthesis ya no emite en su JSON
        slim_picks = [{"rank": 1, "ticker": "STK17", "recommendation": "buy", "confidence": 0.8, "suggested_target_pct": 60.0}]
        hydrate_picks_from_analyses(slim_picks, analyses)
        assert slim_picks[0]["asset_type"] == "stock"
        assert slim_picks[0]["name"] == "Stock 17"
        assert slim_picks[0]["composite_score"] == 7.7
        assert slim_picks[0]["technical_score"] == 7
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_pre_critique_gate_skips_vetoed_picks() -> bool:
    print("[6] Pre-critique gate evita gastar Critic en picks vetados...", end=" ")
    try:
        from agents import supervisor_agent as sup

        seen_by_critic: list[str] = []

        class _FakeCritic:
            def review(self, picks, analyses, **kw):
                seen_by_critic.extend(p["ticker"] for p in picks)
                return {
                    "verdicts": [{"ticker": p["ticker"], "verdict": "keep", "reason": "ok"} for p in picks],
                    "market_note": "ok",
                }

        orig_critic = sup.AGENTS.critic
        orig_get_session = sup.get_session
        sup.AGENTS.critic = _FakeCritic()
        from contextlib import contextmanager
        @contextmanager
        def _noop_session():
            yield SimpleNamespace(add=lambda *a, **k: None)
        sup.get_session = _noop_session
        try:
            state = {
                "run_id": "test-run-pre-crit",
                "watchlist": {"analysis": {"critique": {"enabled": True}}, "risk": {"hard_negative_veto": True}},
                "analyses": [
                    {"ticker": "GOOD", "composite_score": 7.8, "sentiment_data": {"hard_negative_events": []}},
                    {"ticker": "LOW", "composite_score": 4.0, "sentiment_data": {"hard_negative_events": []}},
                    {"ticker": "DIL", "composite_score": 8.0, "sentiment_data": {"hard_negative_events": [
                        {"type": "dilution", "evidence": "DIL announces offering", "confirmed": True}
                    ]}},
                ],
                "synthesis_result": {
                    "top_picks": [
                        {"rank": 1, "ticker": "GOOD", "confidence": 0.8, "suggested_target_pct": 60.0},
                        {"rank": 2, "ticker": "LOW", "confidence": 0.8, "suggested_target_pct": 60.0},
                        {"rank": 3, "ticker": "DIL", "confidence": 0.8, "suggested_target_pct": 60.0},
                        {"rank": 4, "ticker": "GHOST", "confidence": 0.8, "suggested_target_pct": 60.0},
                    ]
                },
            }
            out = sup.critique_node(state)
        finally:
            sup.AGENTS.critic = orig_critic
            sup.get_session = orig_get_session

        # Solo GOOD debio llegar al LLM critico; LOW, DIL y GHOST se vetaron ANTES
        assert seen_by_critic == ["GOOD"], seen_by_critic
        assert [p["ticker"] for p in out["synthesis_result"]["top_picks"]] == ["GOOD"]
        assert len(out["synthesis_result"]["_pre_critique_adjustments"]) == 3
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def test_end_to_end_pipeline_mocked_and_db_compat() -> bool:
    print("[7] Pipeline end-to-end LangGraph + telemetria + compat BD crypto...", end=" ")
    try:
        import numpy as np
        import pandas as pd
        import sqlalchemy
        from sqlalchemy.orm import sessionmaker

        from agents import base_agent, supervisor_agent as sup
        from analysis import performance
        from backtesting import backtester
        from screeners.stock_screener import StockCandidate
        from storage import db

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db_path = os.path.join(tmpdir, "test_agents.db")
            tmp_reports = os.path.join(tmpdir, "reports")
            os.environ["REPORTS_DIR"] = tmp_reports

            # Aislar SQLite a un fichero temporal
            orig_engine = db.engine
            orig_session_local = db.SessionLocal
            orig_db_path = db.DB_PATH

            test_engine = sqlalchemy.create_engine(
                f"sqlite:///{tmp_db_path}",
                connect_args={"check_same_thread": False},
            )
            db.DB_PATH = tmp_db_path
            db.engine = test_engine
            db.SessionLocal = sessionmaker(bind=test_engine, expire_on_commit=False)
            db.init_db()

            # Insertar una fila historica de crypto para probar compatibilidad
            with db.get_session() as sess:
                sess.add(db.TopPick(
                    run_id="legacy-run",
                    picked_at=datetime.utcnow() - timedelta(days=40),
                    ticker="bitcoin",
                    asset_type="crypto",
                    rank=1,
                    composite_score=8.0,
                    confidence=0.8,
                    entry_price=90000.0,
                    target_price=120000.0,
                    stop_loss=72000.0,
                ))

            # Generar OHLCV sintetico para 15 stocks
            idx = pd.date_range("2025-11-01", periods=260, freq="B")
            close = pd.Series(20.0 + np.arange(260) * 0.05, index=idx)
            ohlcv = pd.DataFrame({
                "Open": close * 0.995,
                "High": close * 1.02,
                "Low": close * 0.98,
                "Close": close,
                "Volume": pd.Series([1_000_000] * 260, index=idx),
            })

            tickers = [f"T{i:02d}" for i in range(15)]
            fake_cands = [
                StockCandidate(
                    ticker=t, name=f"Corp {t}", market_cap=500_000_000,
                    price=float(close.iloc[-1]), avg_volume=1_000_000,
                    volume_today=1_500_000, volume_spike=1.5,
                    return_1mo=12.0, return_3mo=25.0, rsi_14=58.0,
                    pct_from_52w_high=-6.0, pct_from_52w_low=45.0,
                    sector="Technology" if i % 2 == 0 else "Healthcare",
                    why_passed=["return_1mo>=5%"],
                    momentum_score=70.0,
                )
                for i, t in enumerate(tickers)
            ]
            fake_stocks = {
                t: {
                    "ohlcv": ohlcv,
                    "fundamentals": {"revenue_growth": 0.35, "profit_margin": -0.05, "debt_to_equity": 0.4, "market_cap": 5e8},
                    "meta": {"name": f"Corp {t}", "sector": "Technology" if i % 2 == 0 else "Healthcare", "country": "US", "currency": "USD", "exchange": "NMS"},
                }
                for i, t in enumerate(tickers)
            }

            call_counts = {"fast": 0, "mid": 0, "synth": 0, "critic": 0}
            seen_synth_count: list[int] = []

            class _FakeCompletions:
                def create(self, **kwargs):
                    alias = kwargs["model"]
                    user_msg = kwargs["messages"][1]["content"]
                    if alias == "fast-agent":
                        call_counts["fast"] += 1
                        assert kwargs.get("reasoning_effort") == "none"
                        assert kwargs.get("response_format") == {"type": "json_object"}
                        if "indicadores tecnicos" in user_msg:
                            # T00..T09 sacan score 8, T10..T14 sacan score 3 (filtrados por embudo)
                            is_low = any(f"para T{i:02d}:" in user_msg for i in range(10, 15))
                            payload = {
                                "score": 3 if is_low else 8,
                                "signal": "sell" if is_low else "buy",
                                "confidence": 0.75,
                                "key_observations": ["ok"],
                                "risk_level": "medium",
                                "timeframe": "weeks",
                                "setup_type": "early_breakout",
                                "reasoning": "ok",
                            }
                        else:
                            payload = {
                                "score": 7,
                                "sentiment": "bullish",
                                "confidence": 0.7,
                                "dominant_themes": ["contract"],
                                "specific_catalysts": ["contract"],
                                "negative_catalysts": [],
                                "hard_negative_events": [],
                                "catalyst_urgency": "near_term",
                                "news_count_analyzed": 1,
                                "reasoning": "ok",
                            }
                        model_resp = "gpt-6-luna"
                        usage = SimpleNamespace(
                            prompt_tokens=900, completion_tokens=180,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
                        )
                    elif alias == "mid-agent":
                        call_counts["mid"] += 1
                        assert "temperature" not in kwargs
                        assert kwargs.get("reasoning_effort") == "low"
                        payload = {
                            "score": 8, "confidence": 0.75, "growth_profile": "hyper_growth",
                            "moat_strength": "moderate", "financial_runway": "strong",
                            "valuation_view": "fair_for_growth", "squeeze_setup": "moderate",
                            "insider_signal": "neutral", "key_strengths": ["growth"],
                            "key_risks": ["margins"], "catalyst_potential": "high",
                            "reasoning": "strong growth",
                        }
                        model_resp = "gpt-6.2-sol"
                        usage = SimpleNamespace(
                            prompt_tokens=1400, completion_tokens=320,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=1000),
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=120),
                        )
                    elif alias == "synthesis-agent":
                        call_counts["synth"] += 1
                        assert "temperature" not in kwargs
                        assert kwargs.get("reasoning_effort") == "medium"
                        # Extraer cuantos activos llegaron al prompt
                        import re as _re
                        m = _re.search(r"ANALISIS DE ACCIONES ELEGIBLES \((\d+) de", user_msg)
                        if m:
                            seen_synth_count.append(int(m.group(1)))
                        payload = {
                            "market_context": "Mercado constructivo.",
                            "macro_regime": "risk_on",
                            "top_picks": [
                                {
                                    "rank": 1, "ticker": "T00", "recommendation": "buy",
                                    "confidence": 0.8, "thesis": "Breakout",
                                    "entry_rationale": "Ahora", "key_catalysts": ["contract"],
                                    "main_risk": "Ejecucion", "time_horizon": "weeks",
                                    "suggested_target_pct": 60.0, "setup_type": "early_breakout",
                                },
                                {
                                    "rank": 2, "ticker": "T01", "recommendation": "buy",
                                    "confidence": 0.75, "thesis": "Growth",
                                    "entry_rationale": "Ahora", "key_catalysts": ["growth"],
                                    "main_risk": "Margen", "time_horizon": "weeks",
                                    "suggested_target_pct": 55.0, "setup_type": "squeeze_release",
                                },
                            ],
                            "assets_to_avoid": [],
                            "avoid_reasoning": "",
                            "portfolio_note": "Balanceado.",
                        }
                        model_resp = "gpt-6.2-sol"
                        usage = SimpleNamespace(
                            prompt_tokens=4500, completion_tokens=1800,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=900),
                        )
                    else:  # critic-agent
                        call_counts["critic"] += 1
                        assert "temperature" not in kwargs
                        assert kwargs.get("reasoning_effort") == "low"
                        payload = {
                            "verdicts": [
                                {"ticker": "T00", "verdict": "keep", "premortem": "x", "data_inconsistencies": [], "reason": "solido"},
                                {"ticker": "T01", "verdict": "trim", "premortem": "y", "data_inconsistencies": [], "reason": "margen ajustado"},
                            ],
                            "market_note": "ok",
                        }
                        model_resp = "gpt-6.1-terra"
                        usage = SimpleNamespace(
                            prompt_tokens=2000, completion_tokens=600,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=200),
                        )

                    return SimpleNamespace(
                        model=model_resp,
                        usage=usage,
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                    )

            fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

            # Patch collectors + proxy client
            origs = (
                sup.build_stock_universe, sup.screen_stocks, sup.fetch_stock_data,
                sup.find_upcoming_earnings, sup.fetch_all_news, sup.find_news_catalysts,
                sup.enrich_fundamentals, sup.fetch_benchmark_ohlcv,
                base_agent._get_proxy_client, base_agent.LITELLM_USE_PROXY,
            )
            sup.build_stock_universe = lambda static, cfg: tickers
            sup.screen_stocks = lambda u, cfg, **kw: fake_cands
            sup.fetch_stock_data = lambda tks, p: fake_stocks
            sup.find_upcoming_earnings = lambda tks, days_window=7: {}
            sup.fetch_all_news = lambda tks, **kw: {
                "market_general": [{"title": "Market steady", "source": "cnbc"}],
                "ticker_specific": {t: [{"title": f"{t} wins contract", "source": "reuters"}] for t in tickers[:6]},
            }
            sup.find_news_catalysts = lambda ts, kws: {}
            sup.enrich_fundamentals = lambda s, **kw: {"finra": 0, "sec_fund": 0, "insider": 0}
            sup.fetch_benchmark_ohlcv = lambda t, p: ohlcv
            base_agent._get_proxy_client = lambda: fake_client
            base_agent.LITELLM_USE_PROXY = True

            try:
                watchlist = {
                    "stock_screener": {"data_source": "yfinance", "max_candidates": 25},
                    "catalyst_screener": {"enabled": True, "news_max_queries": 12, "news_keywords": []},
                    "analysis": {
                        "period": "1y",
                        "top_n_results": 10,
                        "synthesis_max_assets": 12,
                        "fundamental_funnel": {"enabled": True, "top_k": 8, "min_pre_score": 5.0},
                        "critique": {"enabled": True},
                        "followup": {"enabled": True, "lookback_days": 14},
                        "weights": {"technical": 0.50, "fundamental": 0.20, "sentiment": 0.30},
                    },
                    "risk": {
                        "default_target_pct": [25, 80],
                        "default_stop_pct": [-15, -25],
                        "max_position_size_pct": 5.0,
                        "risk_per_trade_pct": 0.25,
                        "atr_stop_multiple": 3.0,
                        "hard_negative_veto": True,
                        "critique_trim_factor": 0.5,
                    },
                    "backtesting": {"benchmark": "IWM"},
                }
                report_path = sup.run_pipeline(watchlist)

                # Verificaciones clave de eficiencia:
                # - 15 stocks -> 15 Tech + 6 Sent (solo los con noticias!) = 21 llamadas fast-agent
                assert call_counts["fast"] == 21, call_counts
                # - Embudo top_k=8 -> exactamente 8 llamadas a FundamentalAgent (NO 15!)
                assert call_counts["mid"] == 8, call_counts
                # - Poda de sintesis: T10..T14 tienen pre_score < 5 -> solo 10 elegibles llegan a Synthesis
                assert call_counts["synth"] == 1 and seen_synth_count == [10], (call_counts, seen_synth_count)
                assert call_counts["critic"] == 1, call_counts

                # Verificar artefactos generados (MD, HTML, JSON con _cost_summary)
                assert Path(report_path).exists()
                assert Path(report_path[:-3] + ".html").exists()
                synth_json = json.loads(Path(report_path[:-3] + "_synthesis.json").read_text(encoding="utf-8"))
                assert synth_json["synthesis"]["_cost_summary"]["llm_calls"] == 31
                assert synth_json["synthesis"]["_cost_summary"]["estimated_cost_usd"] > 0

                # Verificar persistencia en SQLite (AgentRun con costes + 15 AssetAnalysis unicas)
                with db.get_session() as sess:
                    run = sess.query(db.AgentRun).order_by(db.AgentRun.id.desc()).first()
                    assert run.status == "completed"
                    assert run.n_stocks == 15 and run.n_crypto == 0
                    assert run.llm_calls == 31
                    assert run.estimated_cost_usd > 0
                    n_analyses = sess.query(db.AssetAnalysis).filter_by(run_id=run.run_id).count()
                    assert n_analyses == 15, n_analyses
                    picks = sess.query(db.TopPick).filter_by(run_id=run.run_id).all()
                    assert len(picks) == 2 and all(p.asset_type == "stock" for p in picks)

                # Verificar tolerancia a la fila historica de crypto en performance y backtester
                rep = performance.build_report()
                assert rep.total_picks == 2  # ignora la fila historica 'bitcoin' (crypto)
                # Backtester ignora crypto legacy sin llamar a CoinGecko ni fallar
                n_bt = backtester.run_pending_backtests(str(ROOT / "config/watchlist.yaml"))
                assert n_bt == 0
            finally:
                (
                    sup.build_stock_universe, sup.screen_stocks, sup.fetch_stock_data,
                    sup.find_upcoming_earnings, sup.fetch_all_news, sup.find_news_catalysts,
                    sup.enrich_fundamentals, sup.fetch_benchmark_ohlcv,
                    base_agent._get_proxy_client, base_agent.LITELLM_USE_PROXY,
                ) = origs
                db.engine = orig_engine
                db.SessionLocal = orig_session_local
                db.DB_PATH = orig_db_path
                test_engine.dispose()

        print(f"OK (calls={call_counts}, synth_in={seen_synth_count[0]}/15)")
        return True
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"FAIL: {exc}")
        return False


def test_edge_cases_and_db_migration() -> bool:
    print("[8] Edge cases (0 stocks, 0 fundamental) + migracion SQLite...", end=" ")
    try:
        import sqlite3
        import sqlalchemy
        from sqlalchemy.orm import sessionmaker

        from agents import supervisor_agent as sup
        from storage import db

        # 1) Migracion idempotente de una BD legacy sin columnas de coste
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_db = os.path.join(tmpdir, "legacy.db")
            conn = sqlite3.connect(legacy_db)
            conn.execute(
                "CREATE TABLE agent_runs (id INTEGER PRIMARY KEY, run_id TEXT, "
                "started_at TEXT, finished_at TEXT, status TEXT, duration_s REAL, "
                "report_path TEXT, error TEXT, n_stocks INTEGER, n_crypto INTEGER, n_news INTEGER)"
            )
            conn.commit()
            conn.close()

            orig_engine, orig_sl, orig_path = db.engine, db.SessionLocal, db.DB_PATH
            test_engine = sqlalchemy.create_engine(f"sqlite:///{legacy_db}")
            db.DB_PATH = legacy_db
            db.engine = test_engine
            db.SessionLocal = sessionmaker(bind=test_engine, expire_on_commit=False)
            try:
                db.init_db()
                cols = db._existing_columns("agent_runs")
                for expected_col in (
                    "llm_calls", "input_tokens", "cached_tokens",
                    "output_tokens", "reasoning_tokens", "estimated_cost_usd",
                    "cost_breakdown_json",
                ):
                    assert expected_col in cols, expected_col
            finally:
                db.engine, db.SessionLocal, db.DB_PATH = orig_engine, orig_sl, orig_path
                test_engine.dispose()

        # 2) Routing edge cases en fan_out_fast y fan_out_fundamental
        assert sup.fan_out_fast({"run_id": "r", "raw_stock_data": {}}) == "synthesis"
        assert sup.fan_out_fundamental({"run_id": "r", "fundamental_tickers": []}) == "merge_analyses"
        print("OK")
        return True
    except Exception as exc:
        print(f"FAIL: {exc}")
        return False


def main() -> int:
    print("=" * 60)
    print(" Efficiency & 100% OpenAI Architecture Tests (offline)")
    print("=" * 60)
    results = [
        test_litellm_config_100pct_openai(),
        test_watchlist_stocks_only(),
        test_base_agent_sampling_and_cost_tracker(),
        test_two_stage_fundamental_funnel(),
        test_synthesis_pruning_and_hydration(),
        test_pre_critique_gate_skips_vetoed_picks(),
        test_end_to_end_pipeline_mocked_and_db_compat(),
        test_edge_cases_and_db_migration(),
    ]
    print("-" * 60)
    ok = sum(results)
    total = len(results)
    print(f"Resultado: {ok}/{total} tests OK")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())

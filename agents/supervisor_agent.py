"""
Supervisor del pipeline de analisis (solo stocks, 100% OpenAI).

Implementado con LangGraph y embudo en 2 etapas para minimizar coste:

  collect_data (screener + fetch + earnings + news + EDGAR/FINRA + IWM)
        |  fan-out paralelo (Send por accion)
        v
  analyze_stock_fast (TechnicalAgent + SentimentAgent en gpt-6-luna)
        |  fan-in
        v
  select_fundamental (embudo determinista: descarta negativos duros y
                      pre_score bajo; selecciona top-K para Fundamental)
        |  fan-out paralelo (Send solo para top-K)
        v
  analyze_fundamental (FundamentalAgent en gpt-6.2-sol, reasoning=low)
        |  fan-in
        v
  merge_analyses (recalcula composite + persiste AssetAnalysis 1 vez/ticker)
        |
        v
  synthesis (SynthesisAgent en gpt-6.2-sol, reasoning=medium; input podado)
        |
        v
  critique (hidrata scores + integridad + veto negativos duros ANTES de llamar
            a CriticAgent en gpt-6.1-terra, reasoning=low)
        |
        v
  risk_mgmt (capa determinista: apply_critique + stop ATR + sizing riesgo fijo)
        |
        v
  generate_report (Markdown + HTML + _synthesis.json + telemetria de coste)
"""
from __future__ import annotations

import copy
import json
import logging
import operator
import os
import uuid
from datetime import datetime
from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import Send

from agents.base_agent import COST_TRACKER
from agents.critic_agent import CriticAgent
from agents.fundamental_agent import FundamentalAgent
from agents.sentiment_agent import SentimentAgent
from agents.synthesis_agent import SynthesisAgent
from agents.technical_agent import TechnicalAgent
from analysis.followup import build_followup_watch, classify_repeats
from analysis.indicators import (
    SECTOR_ETFS,
    calculate_indicators,
    compute_market_regime,
    sector_to_etf,
)
from analysis.performance import build_calibration_brief
from analysis.report_html import render_html
from analysis.risk_manager import (
    apply_critique,
    apply_risk_management,
    compute_sector_exposure,
    enforce_hard_negative_veto,
    enforce_pick_integrity,
    has_confirmed_hard_negative,
    hydrate_picks_from_analyses,
)
from collectors.fundamentals_enricher import enrich_fundamentals
from collectors.news_collector import fetch_all_news
from collectors.stock_collector import fetch_benchmark_ohlcv, fetch_stock_data
from collectors.universe_builder import build_stock_universe
from screeners.catalyst_screener import (
    find_news_catalysts,
    find_upcoming_earnings,
    merge_catalysts,
)
from screeners.stock_screener import screen_stocks
from storage.db import (
    AgentRun,
    CriticVerdict,
    TopPick,
    checkpoint_db,
    get_active_weights,
    get_recent_top_picks,
    get_session,
    init_db,
    save_alert,
    save_analysis,
)

logger = logging.getLogger(__name__)

ALERT_CONFIDENCE_THRESHOLD = float(os.getenv("ALERT_CONFIDENCE_THRESHOLD", "0.80"))


# ============================================================
# Registry singleton de agentes
# ============================================================
class _AgentRegistry:
    def __init__(self) -> None:
        self.technical: TechnicalAgent | None = None
        self.fundamental: FundamentalAgent | None = None
        self.sentiment: SentimentAgent | None = None
        self.synthesis: SynthesisAgent | None = None
        self.critic: CriticAgent | None = None

    def get_technical(self) -> TechnicalAgent:
        if self.technical is None:
            self.technical = TechnicalAgent()
        return self.technical

    def get_fundamental(self) -> FundamentalAgent:
        if self.fundamental is None:
            self.fundamental = FundamentalAgent()
        return self.fundamental

    def get_sentiment(self) -> SentimentAgent:
        if self.sentiment is None:
            self.sentiment = SentimentAgent()
        return self.sentiment

    def get_synthesis(self) -> SynthesisAgent:
        if self.synthesis is None:
            self.synthesis = SynthesisAgent()
        return self.synthesis

    def get_critic(self) -> CriticAgent:
        if self.critic is None:
            self.critic = CriticAgent()
        return self.critic


AGENTS = _AgentRegistry()


def _signal_from_score(score) -> str | None:
    """Mapea un score 0-10 a una etiqueta tipo signal para alineamiento."""
    if score is None:
        return None
    try:
        s = float(score)
    except (TypeError, ValueError):
        return None
    if s >= 8.5:
        return "strong_buy"
    if s >= 6.5:
        return "buy"
    if s <= 1.5:
        return "strong_sell"
    if s <= 3.5:
        return "sell"
    return "hold"


def _agent_score(result) -> float | None:
    """Score real de un agente, o None si el agente fallo (`_error`)."""
    if not isinstance(result, dict) or result.get("_error"):
        return None
    s = result.get("score")
    try:
        return float(s) if s is not None else None
    except (TypeError, ValueError):
        return None


def _weighted_avg(parts: list[tuple]) -> float | None:
    """Media ponderada que ignora componentes None y renormaliza los pesos."""
    num = 0.0
    wsum = 0.0
    for value, w in parts:
        if value is None or w is None or w <= 0:
            continue
        num += float(value) * float(w)
        wsum += float(w)
    return (num / wsum) if wsum > 0 else None


def select_tickers_for_fundamental(
    fast_analyses: list[dict],
    catalysts: dict,
    funnel_cfg: dict,
) -> list[str]:
    """
    Embudo determinista de 2 etapas (Python puro, $0):
    Decide que tickers pasan a FundamentalAgent (`gpt-6.2-sol`) tras la fase
    rapida (`TechnicalAgent` + `SentimentAgent` en `gpt-6-luna`).

    Reglas (R1):
      - Excluye SIEMPRE tickers con negativos duros confirmados (incl. 8-K 3.01/4.02).
      - Los tickers rescatados por carriles fundamentales (`from_signal_lane=True`:
        insider_cluster, squeeze, SUE) tienen hasta `max_signal_lane_slots`
        (default 4) plazas reservadas si alcanzan `signal_lane_min_pre_score`
        (default 3.5), evitando que tickers de nota tecnica 2/10 desplacen a los
        mejores setups tecnicos del run.
      - El resto de plazas hasta `top_k` se asignan por `(pre_score, priority_boost)`
        DESC entre los que superan `min_pre_score` (mas sobrantes de signal lane
        si superan `min_pre_score`).
    """
    enabled = bool(funnel_cfg.get("enabled", True))
    top_k = int(funnel_cfg.get("top_k", 10))
    min_pre_score = float(funnel_cfg.get("min_pre_score", 4.5))
    max_signal_slots = int(funnel_cfg.get("max_signal_lane_slots", 4))
    sig_min_pre = float(funnel_cfg.get("signal_lane_min_pre_score", 3.5))

    signal_lane_cands: list[tuple[float, int, str]] = []
    regular_cands: list[tuple[float, int, str]] = []
    for a in fast_analyses:
        tk = a.get("ticker")
        if not tk:
            continue
        if has_confirmed_hard_negative(a):
            logger.info("Fundamental funnel: %s omitido (negativo duro confirmado)", tk)
            continue
        pre = a.get("pre_score")
        boost = int(catalysts.get(tk, {}).get("priority_boost", 0))
        is_signal = bool(a.get("from_signal_lane"))
        if not enabled:
            regular_cands.append((float(pre or 0.0), boost, tk))
            continue
        if is_signal and pre is not None and float(pre) >= sig_min_pre:
            signal_lane_cands.append((float(pre), boost, tk))
            continue
        if pre is None or float(pre) < min_pre_score:
            logger.info(
                "Fundamental funnel: %s omitido (pre_score=%s < %.1f)",
                tk, pre, min_pre_score,
            )
            continue
        regular_cands.append((float(pre), boost, tk))

    signal_lane_cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    regular_cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

    if not enabled:
        return [tk for _, _, tk in regular_cands]

    cap_sig = max(0, min(max_signal_slots, top_k)) if top_k > 0 else len(signal_lane_cands)
    reserved = signal_lane_cands[:cap_sig]
    overflow_sig = [c for c in signal_lane_cands[cap_sig:] if c[0] >= min_pre_score]
    remaining_pool = sorted(
        regular_cands + overflow_sig,
        key=lambda x: (x[0], x[1], x[2]),
        reverse=True,
    )
    ordered = reserved + remaining_pool
    if top_k > 0:
        return [tk for _, _, tk in ordered[:top_k]]
    return [tk for _, _, tk in ordered]


def _compute_cross_sectional_percentiles(stocks: dict) -> dict[str, dict[str, int]]:
    """
    R6: percentiles cross-sectional (0-100) dentro del batch actual para romper
    la compresion de scores absolutos. Devuelve {ticker: {metric_pctile: int}}.
    """
    metrics: dict[str, dict[str, float]] = {
        "momentum_score_pctile": {},
        "volume_spike_pctile": {},
        "rev_growth_pctile": {},
    }
    for tk, d in stocks.items():
        scr = d.get("screener") or {}
        fund = d.get("fundamentals") or {}
        if scr.get("momentum_score") is not None:
            metrics["momentum_score_pctile"][tk] = float(scr["momentum_score"])
        if scr.get("volume_spike") is not None:
            metrics["volume_spike_pctile"][tk] = float(scr["volume_spike"])
        if fund.get("revenue_growth") is not None:
            metrics["rev_growth_pctile"][tk] = float(fund["revenue_growth"])

    out: dict[str, dict[str, int]] = {tk: {} for tk in stocks}
    for m_name, vals in metrics.items():
        n = len(vals)
        if n < 2:
            continue
        sorted_items = sorted(vals.items(), key=lambda kv: kv[1])
        # Rango promedio en empates (evita sesgo arbitrario por orden de dict)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sorted_items[j + 1][1] == sorted_items[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0
            pctile = int(round(avg_rank / (n - 1) * 100))
            for k in range(i, j + 1):
                out[sorted_items[k][0]][m_name] = pctile
            i = j + 1
    return out


def _sector_context_for(meta: dict, market_regime: dict) -> str:
    """R6: construye una linea de contexto del ETF sectorial para un stock."""
    etf = sector_to_etf(meta.get("sector"), meta.get("industry"))
    if not etf:
        return ""
    rot = (market_regime.get("sector_rotation") or {}).get(etf)
    if not isinstance(rot, dict):
        return ""
    r1m = rot.get("return_1m_pct")
    r3m = rot.get("return_3m_pct")
    parts = [f"{etf} ({rot.get('sector', etf)})"]
    if r1m is not None:
        parts.append(f"1m={r1m:+.1f}%")
    if r3m is not None:
        parts.append(f"3m={r3m:+.1f}%")
    parts.append(f"trend={rot.get('trend', 'neutral')}")
    return " | ".join(parts)


# ============================================================
# Estado del grafo
# ============================================================
class PipelineState(TypedDict, total=False):
    run_id: str
    watchlist: dict
    raw_stock_data: dict
    raw_news: dict
    catalysts: dict                        # {ticker: {earnings, binary_earnings_risk, news_keywords, priority_boost}}
    benchmark_ohlcv: object                # DataFrame del benchmark de equities (IWM/SPY)
    market_regime: dict                    # R2: regimen macro cuantitativo 4 estados
    batch_percentiles: dict                # R6: percentiles cross-sectional por ticker
    calibration_brief: str                 # R8: memoria estadistica desde SQLite
    stock_weights: dict
    fast_analyses: Annotated[list, operator.add]
    fundamental_tickers: list[str]
    fundamental_analyses: Annotated[list, operator.add]
    analyses: list
    synthesis_result: dict
    report_path: str


# ============================================================
# Nodos
# ============================================================
def _load_universe(path: str = "config/universe.yaml") -> dict:
    """Carga el universo base de tickers para el screener."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_stock_weights(
    watchlist: dict,
    run_id: str,
    market_regime: dict | None = None,
) -> dict:
    """
    Si hay pesos aprendidos en BD (n>=100) los usa; si no, selecciona los pesos
    del YAML adaptados al regimen macro:
      - risk_on_easing -> `weights` (50/20/30, momentum/timing lidera)
      - selective_high_rates / vol_inflection / risk_off_stress ->
        `weights_defensive` (35/40/25, calidad/balance fundamental pesa mas)
    """
    analysis_cfg = watchlist["analysis"]
    yaml_stock = analysis_cfg["weights"]
    yaml_defensive = analysis_cfg.get("weights_defensive")
    stock_w = get_active_weights("stock")
    stock_active = {k: v for k, v in stock_w.items() if isinstance(v, (int, float))}

    if stock_w.get("_source", "").startswith("learned"):
        stock_final = stock_active
        src = stock_w.get("_source", "learned")
    else:
        detailed = (market_regime or {}).get("detailed_regime")
        if yaml_defensive and detailed in (
            "selective_high_rates", "vol_inflection", "risk_off_stress",
        ):
            stock_final = yaml_defensive
            src = f"yaml_defensive ({detailed})"
        else:
            stock_final = yaml_stock
            src = f"yaml_default ({detailed or 'default'})"

    logger.info("[%s] Weights -- stock: %s (%s)", run_id, stock_final, src)
    return stock_final


def collect_data_node(state: PipelineState) -> dict:
    """
    Pipeline scout (solo stocks):
      1. SCREENING: filtra el universo a ~25 finalistas (Python puro)
      2. FETCH: descarga datos completos solo de los finalistas
      3. NEWS + CATALYSTS + EDGAR/FINRA + BENCHMARK IWM
    """
    logger.info("[%s] [SCREENING] Starting small-cap stock scout...", state["run_id"])
    cfg = state["watchlist"]
    stock_cfg = cfg.get("stock_screener", {})

    universe = _load_universe()
    static_stock_universe = (universe.get("stocks_usa") or []) + (universe.get("stocks_europe") or [])
    stock_universe = build_stock_universe(static_stock_universe, stock_cfg)

    data_source = str(stock_cfg.get("data_source", "yfinance")).lower()
    defer_market_cap = False
    if data_source == "polygon":
        from collectors.polygon_collector import polygon_available, update_price_store
        if polygon_available():
            up = update_price_store(
                days_back=int(stock_cfg.get("polygon_days_back", 400)),
                max_calls=int(stock_cfg.get("polygon_update_max_calls", 20)),
            )
            logger.info("[%s] [POLYGON] store update: %s", state["run_id"], up)
            defer_market_cap = True
        else:
            logger.warning(
                "[%s] data_source=polygon pero POLYGON_API_KEY ausente; usando yfinance",
                state["run_id"],
            )
            data_source = "yfinance"

    max_cand = int(stock_cfg.get("max_candidates", 25))
    if defer_market_cap:
        mult = int(stock_cfg.get("polygon_prefilter_multiple", 3))
        screen_cfg = dict(stock_cfg, max_candidates=max_cand * mult, data_source="polygon")
    else:
        screen_cfg = stock_cfg
    # P6: enrich_meta=False porque fetch_stock_data descarga info acto seguido
    # (ahorra 25 llamadas duplicadas a yf.Ticker().info contra el rate-limit).
    stock_candidates = screen_stocks(stock_universe, screen_cfg, enrich_meta=False)

    finalist_tickers = [c.ticker for c in stock_candidates]
    period = cfg.get("analysis", {}).get("period", "1y")

    logger.info(
        "[%s] [FETCH] Loading detail for %d stock finalists",
        state["run_id"], len(finalist_tickers),
    )
    stocks = fetch_stock_data(finalist_tickers, period) if finalist_tickers else {}

    # R1: filtrar vehiculos no operativos (ETFs, fondos cerrados como EVT,
    # BDCs como FSK/MFIC, SPACs, REITs) antes de gastar noticias o LLMs.
    if stocks:
        dropped_non_eq: list[str] = []
        for tk in list(stocks.keys()):
            meta = stocks[tk].get("meta") or {}
            if meta.get("is_operating_equity") is False:
                dropped_non_eq.append(f"{tk} ({meta.get('non_equity_reason')})")
                del stocks[tk]
        if dropped_non_eq:
            logger.info(
                "[%s] [FILTER] Excluidos %d vehiculos no operativos: %s",
                state["run_id"], len(dropped_non_eq), ", ".join(dropped_non_eq),
            )
            stock_candidates = [c for c in stock_candidates if c.ticker in stocks]
            finalist_tickers = list(stocks.keys())

    if defer_market_cap and stocks:
        min_mc = stock_cfg.get("min_market_cap", 0)
        max_mc = stock_cfg.get("max_market_cap", float("inf"))
        kept: dict = {}
        kept_cands: list = []
        for cand in stock_candidates:
            d = stocks.get(cand.ticker)
            if not d:
                continue
            mc = (d.get("fundamentals", {}).get("market_cap")) or 0
            if min_mc <= mc <= max_mc:
                cand.market_cap = mc
                kept[cand.ticker] = d
                kept_cands.append(cand)
            if len(kept) >= max_cand:
                break
        logger.info(
            "[%s] [POLYGON] market cap diferido: %d finalistas tras filtro small-cap",
            state["run_id"], len(kept),
        )
        stocks = kept
        stock_candidates = kept_cands
        finalist_tickers = list(stocks.keys())

    # P1: propagar señales de carriles ortogonales y payloads ya descargados
    # (residual_momentum, SUE, FINRA short interest, Form 4 insiders) para que
    # nunca se pierdan ni se descarguen dos veces.
    signal_lane_tickers: list[str] = []
    for cand in stock_candidates:
        if cand.ticker not in stocks:
            continue
        stocks[cand.ticker]["screener"] = {
            "why_passed": cand.why_passed,
            "momentum_score": cand.momentum_score,
            "volume_spike": cand.volume_spike,
            "pct_from_52w_high": cand.pct_from_52w_high,
            "residual_momentum": cand.residual_momentum,
            "from_signal_lane": cand.from_signal_lane,
        }
        if cand.from_signal_lane:
            signal_lane_tickers.append(cand.ticker)
        payload = cand.signal_payload or {}
        fund = stocks[cand.ticker].setdefault("fundamentals", {})
        if payload.get("sue_score") is not None:
            fund["sue_score"] = payload["sue_score"]
        if isinstance(payload.get("insider_transactions"), dict):
            fund["insider_transactions"] = payload["insider_transactions"]
        if isinstance(payload.get("short_interest"), dict):
            from collectors.fundamentals_enricher import _merge_finra
            _merge_finra(fund, payload["short_interest"])

    catalyst_cfg = cfg.get("catalyst_screener", {})
    earnings: dict[str, dict] = {}
    if catalyst_cfg.get("enabled", True):
        earnings = find_upcoming_earnings(
            finalist_tickers,
            days_window=catalyst_cfg.get("earnings_within_days", 7),
        )

    ticker_names = {
        t: stocks[t]["meta"].get("name", t)
        for t in finalist_tickers
        if t in stocks
    }
    news_max_q = int(catalyst_cfg.get("news_max_queries", 25))
    news_days_back = int(catalyst_cfg.get("news_days_back", 5))
    news = fetch_all_news(
        finalist_tickers,
        ticker_names=ticker_names,
        priority_tickers=set(earnings.keys()),
        max_ticker_queries=news_max_q,
        ticker_days_back=news_days_back,
    )

    catalysts: dict[str, dict] = {}
    if catalyst_cfg.get("enabled", True):
        news_cats = find_news_catalysts(
            news.get("ticker_specific", {}),
            catalyst_cfg.get("news_keywords", []),
        )
        catalysts = merge_catalysts(earnings, news_cats)

    insider_cfg = cfg.get("insider", {"enabled": True, "lookback_days": 90})
    if stocks:
        # P1: incluir SIEMPRE tickers de carriles ortogonales + catalysts en insiders
        insider_pool: list[str] = []
        for tk in signal_lane_tickers + list(catalysts.keys()):
            if tk not in insider_pool:
                insider_pool.append(tk)
        enrich_fundamentals(
            stocks,
            insider_tickers=(insider_pool[:20] if insider_cfg.get("enabled", True) else []),
            insider_lookback_days=insider_cfg.get("lookback_days", 90),
        )

    bench_ticker = cfg.get("backtesting", {}).get("benchmark", "IWM")
    bench_ohlcv = fetch_benchmark_ohlcv(bench_ticker, period)

    # R2: panel macro cuantitativo completo en paralelo (VIX/VIX3M, 10Y/3M,
    # HYG/IEF credito y 7 ETFs sectoriales). Todo best-effort, $0 APIs.
    from concurrent.futures import ThreadPoolExecutor
    macro_symbols = ["^VIX", "^VIX3M", "^TNX", "^IRX", "HYG", "IEF"] + list(SECTOR_ETFS.keys())
    macro_dfs: dict = {}
    with ThreadPoolExecutor(max_workers=6) as mpool:
        mfuts = {mpool.submit(fetch_benchmark_ohlcv, sym, "6mo"): sym for sym in macro_symbols}
        for fut, sym in mfuts.items():
            try:
                macro_dfs[sym] = fut.result()
            except Exception:
                macro_dfs[sym] = None

    sector_dfs = {etf: macro_dfs.get(etf) for etf in SECTOR_ETFS if macro_dfs.get(etf) is not None}
    market_regime = compute_market_regime(
        bench_ohlcv,
        macro_dfs.get("^VIX"),
        benchmark_name=bench_ticker,
        vix3m_df=macro_dfs.get("^VIX3M"),
        tnx_df=macro_dfs.get("^TNX"),
        irx_df=macro_dfs.get("^IRX"),
        hyg_df=macro_dfs.get("HYG"),
        ief_df=macro_dfs.get("IEF"),
        sector_dfs=sector_dfs,
    )
    logger.info("[%s] [REGIME] %s", state["run_id"], market_regime.get("summary"))

    # R6: percentiles cross-sectional del batch para romper compresion de scores
    batch_percentiles = _compute_cross_sectional_percentiles(stocks) if stocks else {}

    # R8: memoria estadistica propia desde SQLite (activa cuando haya >=25 picks evaluados)
    calibration_brief = ""
    try:
        calibration_brief = build_calibration_brief() or ""
    except Exception as exc:
        logger.debug("[%s] Calibration brief skipped: %s", state["run_id"], exc)

    stock_weights = _resolve_stock_weights(cfg, state["run_id"], market_regime=market_regime)

    logger.info(
        "[%s] [DONE] %d stocks, %d market news, %d catalysts",
        state["run_id"], len(stocks),
        len(news.get("market_general", [])), len(catalysts),
    )

    with get_session() as session:
        run = session.query(AgentRun).filter_by(run_id=state["run_id"]).first()
        if run:
            run.n_stocks = len(stocks)
            run.n_crypto = 0
            run.n_news = len(news.get("market_general", []))
            run.macro_regime = market_regime.get("detailed_regime") or market_regime.get("quantitative_regime")

    return {
        "raw_stock_data": stocks,
        "raw_news": news,
        "catalysts": catalysts,
        "benchmark_ohlcv": bench_ohlcv,
        "market_regime": market_regime,
        "batch_percentiles": batch_percentiles,
        "calibration_brief": calibration_brief,
        "stock_weights": stock_weights,
    }


def fan_out_fast(state: PipelineState):
    """
    Etapa 1 del embudo: fan-out paralelo de Technical + Sentiment (`gpt-6-luna`)
    sobre todos los finalistas, priorizados por catalyst boost.
    """
    stocks = state.get("raw_stock_data") or {}
    if not stocks:
        logger.warning("[%s] No stocks to analyze, routing directly to synthesis", state["run_id"])
        return "synthesis"

    catalysts = state.get("catalysts", {})
    benchmark_ohlcv = state.get("benchmark_ohlcv")
    market_regime = state.get("market_regime") or {}
    regime_guidance = market_regime.get("factor_guidance", "")
    batch_pctiles = state.get("batch_percentiles") or {}
    weights = state["stock_weights"]
    ticker_news = (state.get("raw_news") or {}).get("ticker_specific", {})

    stock_items = list(stocks.items())
    stock_items.sort(
        key=lambda kv: -int(catalysts.get(kv[0], {}).get("priority_boost", 0))
    )

    sends = [
        Send(
            "analyze_stock_fast",
            {
                "run_id": state["run_id"],
                "ticker": ticker,
                "data": data,
                "news": ticker_news.get(ticker, []),
                "weights": weights,
                "catalyst": catalysts.get(ticker, {}),
                "benchmark_ohlcv": benchmark_ohlcv,
                "regime_guidance": regime_guidance,
                "sector_context": _sector_context_for(data.get("meta") or {}, market_regime),
                "batch_pctiles": batch_pctiles.get(ticker) or {},
            },
        )
        for ticker, data in stock_items
    ]
    logger.info("[%s] Stage 1 fan-out: %d stocks -> Technical + Sentiment", state["run_id"], len(sends))
    return sends


def analyze_stock_fast_node(state: dict) -> dict:
    """Fase rapida por accion: indicadores Python + Technical + Sentiment (`gpt-6-luna`)."""
    ticker = state["ticker"]
    data = state["data"]
    weights = state["weights"]
    catalyst = state.get("catalyst") or {}
    benchmark_ohlcv = state.get("benchmark_ohlcv")
    regime_guidance = state.get("regime_guidance") or ""
    sector_context = state.get("sector_context") or ""
    batch_pctiles = state.get("batch_pctiles") or {}

    logger.info("Fast analysis (Tech+Sent): %s", ticker)

    indicators = calculate_indicators(
        data["ohlcv"], benchmark_df=benchmark_ohlcv, benchmark_label="iwm",
    )
    price = indicators.get("price") if indicators else None

    screener_info = data.get("screener") or {}
    if indicators and screener_info:
        indicators["screener_reasons"] = screener_info.get("why_passed")
        indicators["screener_momentum_score"] = screener_info.get("momentum_score")
        if screener_info.get("residual_momentum") is not None:
            indicators["residual_momentum"] = screener_info.get("residual_momentum")
    if indicators and batch_pctiles:
        indicators["batch_percentiles"] = batch_pctiles

    catalyst_articles: list[dict] = []
    if catalyst.get("earnings"):
        earn_ctx = catalyst["earnings"].get("context", "")
        risk_note = (
            " [BINARY GAP RISK - UPCOMING BEFORE REPORT]"
            if catalyst.get("binary_earnings_risk")
            else " [POST-EARNINGS PEAD WINDOW]"
            if earn_ctx == "recent"
            else ""
        )
        catalyst_articles.append({
            "source": "earnings_calendar",
            "title": f"{ticker} earnings {earn_ctx}: {catalyst['earnings'].get('earnings_date')}{risk_note}",
            "description": f"Earnings delta: {catalyst['earnings'].get('days_to')} days",
        })
    for kw in catalyst.get("news_keywords", []):
        catalyst_articles.append({
            "source": "catalyst_match",
            "title": f"News keyword detected: {kw}",
            "description": f"Catalyst-relevant news containing '{kw}'",
        })

    tech = AGENTS.get_technical().analyze(
        ticker,
        indicators or {},
        regime_guidance=regime_guidance,
        sector_context=sector_context,
    )
    sent = AGENTS.get_sentiment().analyze(ticker, state["news"] + catalyst_articles)

    tech_score = _agent_score(tech)
    sent_score = _agent_score(sent)
    pre_score = _weighted_avg([
        (tech_score, weights["technical"]),
        (sent_score, weights["sentiment"]),
    ])

    fast_item = {
        "ticker":             ticker,
        "asset_type":         "stock",
        "name":               data["meta"].get("name", ticker),
        "sector":             data["meta"].get("sector"),
        "currency":           data["meta"].get("currency"),
        "atr_pct_of_price":   (indicators or {}).get("atr_pct_of_price"),
        "price":              price,
        "pre_score":          round(pre_score, 2) if pre_score is not None else None,
        "from_signal_lane":   bool(screener_info.get("from_signal_lane")),
        "sector_etf_context": sector_context,
        "sec_filings":        (data.get("fundamentals") or {}).get("sec_filings"),
        "technical_score":    tech.get("score"),
        "sentiment_score":    sent.get("score"),
        "technical_data":     tech,
        "sentiment_data":     sent,
    }
    return {"fast_analyses": [fast_item]}


def select_fundamental_node(state: PipelineState) -> dict:
    """Selecciona el top-K que justifica llamar a FundamentalAgent (`gpt-6.2-sol`)."""
    fast_analyses = state.get("fast_analyses") or []
    catalysts = state.get("catalysts") or {}
    funnel_cfg = state["watchlist"].get("analysis", {}).get("fundamental_funnel", {}) or {}

    selected = select_tickers_for_fundamental(fast_analyses, catalysts, funnel_cfg)
    logger.info(
        "[%s] Stage 2 funnel: %d/%d stocks selected for FundamentalAgent (gpt-6.2-sol): %s",
        state["run_id"], len(selected), len(fast_analyses), selected,
    )
    return {"fundamental_tickers": selected}


def fan_out_fundamental(state: PipelineState):
    """Lanza FundamentalAgent en paralelo SOLO para los tickers seleccionados."""
    selected = state.get("fundamental_tickers") or []
    if not selected:
        return "merge_analyses"

    stocks = state.get("raw_stock_data") or {}
    market_regime = state.get("market_regime") or {}
    regime_guidance = market_regime.get("factor_guidance", "")
    sends = [
        Send(
            "analyze_fundamental",
            {
                "run_id": state["run_id"],
                "ticker": tk,
                "data": stocks[tk],
                "regime_guidance": regime_guidance,
                "sector_context": _sector_context_for(stocks[tk].get("meta") or {}, market_regime),
            },
        )
        for tk in selected
        if tk in stocks
    ]
    return sends or "merge_analyses"


def analyze_fundamental_node(state: dict) -> dict:
    """Analisis fundamental (`gpt-6.2-sol`, reasoning=low) solo para el top-K."""
    ticker = state["ticker"]
    data = state["data"]
    logger.info("Fundamental analysis (gpt-6.2-sol): %s", ticker)
    fund = AGENTS.get_fundamental().analyze(
        ticker,
        data["fundamentals"],
        data["meta"],
        regime_guidance=state.get("regime_guidance") or "",
        sector_context=state.get("sector_context") or "",
    )
    return {"fundamental_analyses": [{"ticker": ticker, "fundamental_data": fund}]}


def merge_analyses_node(state: PipelineState) -> dict:
    """
    Combina resultados de la fase rapida y la fase fundamental, calcula el
    composite/confidence final, persiste AssetAnalysis UNA sola vez por ticker
    y dispara alertas de alta confianza.
    """
    weights = state["stock_weights"]
    fast_list = state.get("fast_analyses") or []
    fund_by_ticker = {
        f["ticker"]: f["fundamental_data"]
        for f in (state.get("fundamental_analyses") or [])
        if isinstance(f, dict) and f.get("ticker")
    }

    final_analyses: list[dict] = []
    for item in fast_list:
        ticker = item["ticker"]
        tech = item.get("technical_data") or {}
        sent = item.get("sentiment_data") or {}
        fund = fund_by_ticker.get(ticker) or {"_skipped": "filtered_by_two_stage_funnel"}

        tech_score = _agent_score(tech)
        fund_score = _agent_score(fund) if not fund.get("_skipped") else None
        sent_score = _agent_score(sent)

        composite = _weighted_avg([
            (tech_score, weights["technical"]),
            (fund_score, weights["fundamental"]),
            (sent_score, weights["sentiment"]),
        ])
        all_failed = composite is None

        recommendation = (
            "error" if all_failed
            else _signal_from_score(composite) or tech.get("signal", "hold")
        )

        conf_w_sent = float(sent.get("confidence") or 0.50)
        conf_parts: list[tuple] = []
        if tech_score is not None:
            conf_parts.append((float(tech.get("confidence") or 0.55), weights["technical"]))
        if fund_score is not None:
            conf_parts.append((float(fund.get("confidence") or 0.60), weights["fundamental"]))
        if sent_score is not None:
            conf_parts.append((conf_w_sent, weights["sentiment"]))
        aggregated_conf = _weighted_avg(conf_parts) or 0.0

        sigs = [
            _signal_from_score(tech_score),
            _signal_from_score(fund_score),
            _signal_from_score(sent_score),
        ]
        active_sigs = [s for s in sigs if s]
        if len(active_sigs) >= 2 and len(set(active_sigs)) == 1 and active_sigs[0] in (
            "strong_buy", "buy", "strong_sell", "sell",
        ):
            aggregated_conf = min(1.0, aggregated_conf + 0.07)
        aggregated_conf = max(0.0, min(1.0, aggregated_conf))

        analysis = {
            "ticker":               ticker,
            "asset_type":           "stock",
            "name":                 item.get("name", ticker),
            "sector":               item.get("sector"),
            "currency":             item.get("currency"),
            "atr_pct_of_price":     item.get("atr_pct_of_price"),
            "composite_score":      round(composite, 2) if composite is not None else None,
            "technical_score":      tech.get("score"),
            "fundamental_score":    fund.get("score") if not fund.get("_skipped") else None,
            "sentiment_score":      sent.get("score"),
            "recommendation":       recommendation,
            "confidence":           round(aggregated_conf, 3),
            "sentiment_confidence": round(conf_w_sent, 3),
            "technical_data":       tech,
            "fundamental_data":     fund,
            "sentiment_data":       sent,
            "sector_etf_context":   item.get("sector_etf_context"),
            "sec_filings":          item.get("sec_filings"),
            "price":                item.get("price"),
        }
        if all_failed:
            analysis["_error"] = "all_agents_failed"

        save_analysis(state["run_id"], ticker, "stock", analysis, price=item.get("price"))

        if (
            analysis["confidence"] >= ALERT_CONFIDENCE_THRESHOLD
            and analysis["recommendation"] in ("strong_buy", "strong_sell")
        ):
            save_alert(
                state["run_id"],
                ticker,
                severity="warning" if analysis["recommendation"] == "strong_sell" else "info",
                title=f"{ticker}: {analysis['recommendation'].upper()}",
                message=tech.get("reasoning", "")[:500],
            )

        final_analyses.append(analysis)

    return {"analyses": final_analyses}


def synthesis_node(state: PipelineState) -> dict:
    analyses = state.get("analyses") or []
    analysis_cfg = state["watchlist"].get("analysis", {})
    top_n = int(analysis_cfg.get("top_n_results", 10))
    max_assets = int(analysis_cfg.get("synthesis_max_assets", 15))
    market_news = (state.get("raw_news") or {}).get("market_general", [])

    logger.info(
        "[%s] Synthesizing %d analyses (cap=%d) with synthesis-agent...",
        state["run_id"], len(analyses), max_assets,
    )

    if not analyses:
        result = {
            "market_context": "No se pudo recopilar ninguna accion en este run.",
            "top_picks": [],
            "assets_to_avoid": [],
            "avoid_reasoning": "",
            "portfolio_note": "Revisar conectividad y API keys.",
            "macro_regime": "mixed",
        }
        return {"synthesis_result": result}

    result = AGENTS.get_synthesis().synthesize(
        analyses,
        market_news,
        top_n=top_n,
        max_assets=max_assets,
        market_regime=state.get("market_regime"),
        calibration_brief=state.get("calibration_brief") or None,
    )
    return {"synthesis_result": result}


def critique_node(state: PipelineState) -> dict:
    """
    Pre-critique gate determinista + pre-mortem adversarial:
      1. Hidrata scores deterministas que SynthesisAgent ya no repite.
      2. Ejecuta `enforce_pick_integrity` y `enforce_hard_negative_veto` ANTES
         de llamar al LLM critico (ahorra tokens al no auditar picks ya vetados).
      3. Llama a `CriticAgent` (`gpt-6.1-terra`, reasoning=low) solo sobre los
         picks que sobrevivieron.
    """
    result = state.get("synthesis_result") or {}
    picks = result.get("top_picks") or []
    if not picks:
        return {"synthesis_result": result}

    analyses = state.get("analyses") or []
    risk_cfg = state["watchlist"].get("risk", {}) or {}
    crit_cfg = state["watchlist"].get("analysis", {}).get("critique", {}) or {}

    # Conservar propuesta cruda del LLM para trazabilidad
    result.setdefault("_top_picks_raw_llm", copy.deepcopy(picks))

    # Hidratar campos deterministas + vetar ANTES del critico LLM
    hydrate_picks_from_analyses(picks, analyses)
    picks, integrity_adj = enforce_pick_integrity(picks, analyses)
    veto_adj: list[str] = []
    if risk_cfg.get("hard_negative_veto", True):
        picks, veto_adj = enforce_hard_negative_veto(picks, analyses)

    result["top_picks"] = picks
    result["_pre_critique_adjustments"] = integrity_adj + veto_adj
    result["_pre_critique_done"] = True

    if not picks or not crit_cfg.get("enabled", True):
        return {"synthesis_result": result}

    by_ticker = {a.get("ticker"): a for a in analyses}
    pick_analyses = [
        by_ticker[p["ticker"]] for p in picks if p.get("ticker") in by_ticker
    ]

    logger.info(
        "[%s] Critique: pre-mortem de %d picks post-veto con critic-agent...",
        state["run_id"], len(picks),
    )
    verdicts = AGENTS.get_critic().review(
        picks,
        pick_analyses,
        market_regime=state.get("market_regime"),
        calibration_brief=state.get("calibration_brief") or None,
    )

    if not isinstance(verdicts, dict) or verdicts.get("_error"):
        logger.warning(
            "[%s] Critico no disponible (%s); el run sigue SIN pre-mortem",
            state["run_id"],
            (verdicts or {}).get("_error", "respuesta invalida"),
        )
        result["_critique"] = {"_error": (verdicts or {}).get("_error", "invalid")}
        return {"synthesis_result": result}

    result["_critique"] = verdicts
    n_veto = sum(
        1 for v in verdicts.get("verdicts", [])
        if str(v.get("verdict", "")).lower() == "veto"
    )
    n_trim = sum(
        1 for v in verdicts.get("verdicts", [])
        if str(v.get("verdict", "")).lower() == "trim"
    )
    logger.info(
        "[%s] Critique: %d veredictos (%d veto, %d trim)",
        state["run_id"], len(verdicts.get("verdicts", [])), n_veto, n_trim,
    )

    try:
        canonical = {str(t).upper(): t for t in by_ticker}
        with get_session() as session:
            for v in verdicts.get("verdicts", []):
                if not isinstance(v, dict) or not v.get("ticker"):
                    continue
                tk = canonical.get(str(v["ticker"]).upper(), str(v["ticker"]))
                session.add(CriticVerdict(
                    run_id=state["run_id"],
                    ticker=tk,
                    verdict=str(v.get("verdict", "keep")).lower(),
                    reason=(v.get("reason") or v.get("premortem") or "")[:1000],
                ))
    except Exception as exc:
        logger.warning(
            "[%s] No se pudieron persistir los veredictos del critico: %s",
            state["run_id"], exc,
        )
    return {"synthesis_result": result}


def risk_mgmt_node(state: PipelineState) -> dict:
    """
    Capa de gestion de riesgo DETERMINISTA (Python puro, sin LLM):
    aplica veredictos del critico, stops por ATR, sizing por riesgo fijo,
    asimetria minima y caps sectorial/bruto; luego persiste TopPick.
    """
    result = state.get("synthesis_result") or {}
    picks = result.get("top_picks") or []
    pre_adj = list(result.pop("_pre_critique_adjustments", []))
    pre_done = bool(result.pop("_pre_critique_done", False))

    if not picks:
        if pre_adj:
            result["risk_adjustments"] = pre_adj
        return {"synthesis_result": result}

    analyses = state.get("analyses") or []
    price_map  = {a["ticker"]: a.get("price") for a in analyses}
    sector_map = {a["ticker"]: a.get("sector") for a in analyses}
    risk_cfg = state["watchlist"].get("risk", {}) or {}

    if not pre_done:
        result.setdefault("_top_picks_raw_llm", copy.deepcopy(picks))
        hydrate_picks_from_analyses(picks, analyses)
        picks, integrity_adj = enforce_pick_integrity(picks, analyses)
        veto_adj: list[str] = []
        if risk_cfg.get("hard_negative_veto", True):
            picks, veto_adj = enforce_hard_negative_veto(picks, analyses)
        pre_adj = integrity_adj + veto_adj

    crit = result.get("_critique") or {}
    crit_adj: list[str] = []
    if isinstance(crit, dict) and crit.get("verdicts"):
        picks, crit_adj = apply_critique(picks, crit["verdicts"])

    atr_map = {a["ticker"]: a.get("atr_pct_of_price") for a in analyses}
    sec_filings_map = {
        a["ticker"]: a.get("sec_filings")
        for a in analyses
        if isinstance(a.get("sec_filings"), dict)
    }
    kept, adjustments = apply_risk_management(
        picks,
        sector_map,
        risk_cfg,
        atr_map=atr_map,
        catalysts_map=state.get("catalysts"),
        market_regime=state.get("market_regime"),
        sec_filings_map=sec_filings_map,
    )
    all_adjustments = pre_adj + crit_adj + adjustments
    result["top_picks"] = kept
    result["sector_exposure"] = compute_sector_exposure(kept, sector_map)
    if all_adjustments:
        result["risk_adjustments"] = all_adjustments
        logger.info(
            "[%s] Risk layer: %d picks tras validacion (%d ajustes).",
            state["run_id"], len(kept), len(all_adjustments),
        )
        for adj in all_adjustments:
            logger.info("[%s]   risk-adj: %s", state["run_id"], adj)

    def _to_float(x):
        try:
            return float(x) if x is not None else None
        except (TypeError, ValueError):
            return None

    with get_session() as session:
        for pick in kept:
            ticker = pick["ticker"]
            entry = _to_float(price_map.get(ticker))
            if not entry or entry <= 0:
                logger.warning(
                    "[%s] Top pick %s sin precio de entrada valido (%s); se omite del guardado",
                    state["run_id"], ticker, price_map.get(ticker),
                )
                continue
            target_pct = _to_float(pick.get("suggested_target_pct"))
            stop_pct = _to_float(pick.get("suggested_stoploss_pct"))
            target_price = entry * (1 + target_pct / 100) if entry and target_pct else None
            stop_loss = entry * (1 + stop_pct / 100) if entry and stop_pct else None

            rationale_parts = [
                pick.get("thesis", ""),
                pick.get("entry_rationale", ""),
                f"Setup: {pick.get('setup_type', 'n/a')}",
                f"Position size: {pick.get('suggested_position_size_pct', 'n/a')}%",
                f"Asymmetry ratio: {pick.get('asymmetry_ratio', 'n/a')}",
            ]
            full_reasoning = " | ".join(p for p in rationale_parts if p)

            session.add(
                TopPick(
                    run_id=state["run_id"],
                    ticker=ticker,
                    asset_type="stock",
                    rank=pick.get("rank", 0),
                    composite_score=pick.get("composite_score"),
                    confidence=pick.get("confidence"),
                    entry_price=entry,
                    target_price=target_price,
                    stop_loss=stop_loss,
                    time_horizon=pick.get("time_horizon"),
                    reasoning=full_reasoning,
                )
            )

            if (pick.get("confidence") or 0) >= ALERT_CONFIDENCE_THRESHOLD:
                save_alert(
                    state["run_id"],
                    ticker,
                    severity="info",
                    title=f"HIGH CONFIDENCE PICK: {ticker} (#{pick.get('rank')})",
                    message=pick.get("entry_rationale", "")[:500],
                )

    return {"synthesis_result": result}


_REC_ES = {
    "strong_buy": "COMPRA FUERTE", "buy": "COMPRA", "hold": "MANTENER",
    "sell": "VENTA", "strong_sell": "VENTA FUERTE", "error": "ERROR",
}


def _semaforo(score) -> str:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "⚪"
    return "🟢" if s >= 6.5 else "🟡" if s >= 4.0 else "🔴"


def generate_report_node(state: PipelineState) -> dict:
    """Genera el informe en Markdown, HTML visual y JSON de sintesis + telemetria."""
    report_dir = os.getenv("REPORTS_DIR", "outputs/reports")
    os.makedirs(report_dir, exist_ok=True)

    date_str = datetime.now().strftime("%Y-%m-%d_%H%M")
    report_path = os.path.join(report_dir, f"{date_str}_analysis.md")

    synthesis = state.get("synthesis_result") or {}
    picks = synthesis.get("top_picks", [])

    # Adjuntar telemetria de coste LLM del run
    cost_summary = COST_TRACKER.summary()
    synthesis["_cost_summary"] = cost_summary

    critic_by_ticker: dict = {}
    for v in ((synthesis.get("_critique") or {}).get("verdicts") or []):
        if isinstance(v, dict) and v.get("ticker"):
            critic_by_ticker[str(v["ticker"]).upper()] = v

    followup_cfg = state["watchlist"].get("analysis", {}).get("followup", {}) or {}
    if followup_cfg.get("enabled", True):
        lookback = int(followup_cfg.get("lookback_days", 14))
        recent = get_recent_top_picks(lookback, exclude_run_id=state["run_id"])
        n_rep = classify_repeats(picks, recent)
        synthesis["_followup_watch"] = build_followup_watch(
            recent, [p.get("ticker") for p in picks], state.get("analyses", []),
        )
        if n_rep or synthesis["_followup_watch"]:
            logger.info(
                "[%s] Follow-up: %d picks repetidos, %d ideas previas fuera del top",
                state["run_id"], n_rep, len(synthesis["_followup_watch"]),
            )

    lines: list[str] = [
        f"# Informe del scout small-cap (stocks) -- {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        "",
        f"**Régimen de mercado:** {synthesis.get('macro_regime', 'N/A')} | "
        f"**Ideas seleccionadas:** {len(picks)} | "
        f"**Acciones analizadas:** {len(state.get('analyses', []))} | "
        f"**Coste LLM:** ${cost_summary.get('estimated_cost_usd', 0.0):.4f} "
        f"({cost_summary.get('llm_calls', 0)} llamadas)",
        "",
        "> **Cómo leer esto.** Cada idea trae un **Composite** (0-10, calidad global), "
        "una **Asimetría** (cuánto ganas por unidad arriesgada; buscamos ≥2,5:1), un "
        "**Objetivo** (dónde vender con ganancia), un **Stop** (dónde salir para cortar "
        "pérdidas) y un **Tamaño de posición** ya calculado para arriesgar lo mismo en "
        "cada idea. ¿Términos que no entiendes? Ver [GLOSARIO.md](../../GLOSARIO.md).",
        "",
        "> ⚠️ **No es asesoramiento financiero.** Small-cap = alto riesgo: espera "
        "caídas >25% y picks que pueden perder 50%+ en días.",
        "",
        "## Contexto de mercado",
        synthesis.get("market_context", "_N/A_"),
        "",
    ]

    def _pick_block(pick: dict) -> list[str]:
        tk = pick.get("ticker", "").upper()
        conf_pct = int((pick.get("confidence") or 0) * 100)
        asymmetry = pick.get("asymmetry_ratio", "?")
        setup = pick.get("setup_type", "n/a")
        position = pick.get("suggested_position_size_pct", "?")
        comp = pick.get("composite_score")
        comp_str = f"{float(comp):.1f}" if isinstance(comp, (int, float)) else "N/A"
        rec = str(pick.get("recommendation", "hold")).lower()
        block = [
            f"### {_semaforo(comp)} #{pick.get('rank', '?')} {tk} — "
            f"{_REC_ES.get(rec, rec.upper())}",
            "",
            f"> _{pick.get('thesis', pick.get('entry_rationale', 'N/A'))}_",
            "",
        ]
        fu = pick.get("_followup")
        if fu:
            delta = fu.get("delta")
            delta_str = f"{delta:+}" if isinstance(delta, (int, float)) else "N/A"
            block += [
                f"> 🔄 **Seguimiento:** ya señalado el {fu.get('prev_date')} "
                f"(composite {fu.get('prev_composite')} → {comp_str}, Δ{delta_str}). "
                f"**Guía:** {fu.get('guidance')}",
                "",
            ]
        block += [
            "| Composite | Confianza | Asimetría | Tamaño | Horizonte | Setup |",
            "|---|---|---|---|---|---|",
            f"| **{comp_str}/10** | {conf_pct}% | {asymmetry}:1 | {position}% | "
            f"{pick.get('time_horizon', 'N/A')} | {setup} |",
            "",
            f"**Plan de trade:** entrar → objetivo **+{pick.get('suggested_target_pct', 'N/A')}%** "
            f"· stop (salida) **{pick.get('suggested_stoploss_pct', 'N/A')}%**",
            "",
            f"**¿Por qué ahora?** {pick.get('entry_rationale', 'N/A')}",
            "",
            f"**Catalizadores:** {', '.join(pick.get('key_catalysts') or []) or 'N/A'}",
            "",
            f"**Riesgo principal:** {pick.get('main_risk', 'N/A')}",
            "",
            f"**Sub-scores:** Técnico {pick.get('technical_score', 'N/A')}/10 · "
            f"Fundamental {pick.get('fundamental_score', 'N/A')}/10 · "
            f"Sentimiento {pick.get('sentiment_score', 'N/A')}/10",
            "",
        ]
        crit = critic_by_ticker.get(tk)
        if crit and str(crit.get("verdict", "")).lower() in ("keep", "trim"):
            vlabel = "✅ validado" if crit.get("verdict") == "keep" else "✂️ reducido (trim)"
            reason = crit.get("reason") or crit.get("premortem") or ""
            block += [f"**Crítico (2ª opinión):** {vlabel} — {reason}", ""]
        block += ["---", ""]
        return block

    new_picks = [p for p in picks if not p.get("_followup")]
    repeat_picks = [p for p in picks if p.get("_followup")]

    lines += [f"## 🆕 Nuevas ideas ({len(new_picks)})", ""]
    if new_picks:
        for pick in new_picks:
            lines += _pick_block(pick)
    else:
        lines += ["_Ninguna: todas las ideas de hoy son continuación de señales previas._", ""]

    if repeat_picks:
        lines += [
            f"## 🔄 Seguimiento de ideas previas ({len(repeat_picks)})",
            "",
            "_Ya señaladas en runs anteriores. Si ya tienes posición, usa la guía: "
            "no dupliques la compra por inercia._",
            "",
        ]
        for pick in repeat_picks:
            lines += _pick_block(pick)

    watch = synthesis.get("_followup_watch") or []
    if watch:
        lines += [
            "## 👀 Ideas previas fuera del top de hoy",
            "",
            "_Señales recientes que hoy no repiten. Si mantienes posición, revisa la guía; "
            "si no, ignóralas._",
            "",
            "| Ticker | Señalado | Composite entonces | Estado hoy | Guía |",
            "|---|---|---|---|---|",
        ]
        for w in watch:
            lines.append(
                f"| {w['ticker']} | {w['prev_date']} | {w['prev_composite']} "
                f"| {w['status']} | {w['guidance']} |"
            )
        lines.append("")

    if synthesis.get("sector_exposure"):
        lines += ["## Exposición por sector", ""]
        for sector, pct in synthesis["sector_exposure"].items():
            lines.append(f"- {sector}: {pct}%")
        lines.append("")

    if synthesis.get("risk_adjustments"):
        lines += [
            "## Ajustes automáticos de riesgo",
            "",
            "_Lo que la capa determinista (sin LLM) corrigió sobre la propuesta: "
            "stops por volatilidad (ATR), tamaños por riesgo fijo, vetos y trims._",
            "",
        ]
        for adj in synthesis["risk_adjustments"]:
            lines.append(f"- {adj}")
        lines.append("")

    if synthesis.get("assets_to_avoid"):
        lines += [
            "## Activos a evitar",
            "",
            "**" + ", ".join(synthesis["assets_to_avoid"]) + "**",
            "",
            synthesis.get("avoid_reasoning", ""),
            "",
        ]

    lines += [
        "## Nota de cartera",
        "",
        synthesis.get("portfolio_note", ""),
        "",
    ]

    if cost_summary.get("by_agent"):
        lines += [
            "## Telemetría de uso y coste LLM",
            "",
            "| Agente | Llamadas | Input tok | Cached tok | Output tok | Reasoning tok | Coste USD |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for ag_name, stats in cost_summary["by_agent"].items():
            lines.append(
                f"| {ag_name} | {stats['calls']} | {stats['input_tokens']:,} "
                f"| {stats['cached_tokens']:,} | {stats['output_tokens']:,} "
                f"| {stats['reasoning_tokens']:,} | ${stats['cost_usd']:.4f} |"
            )
        lines.append(
            f"| **TOTAL** | **{cost_summary['llm_calls']}** "
            f"| **{cost_summary['input_tokens']:,}** "
            f"| **{cost_summary['cached_tokens']:,}** "
            f"| **{cost_summary['output_tokens']:,}** "
            f"| **{cost_summary['reasoning_tokens']:,}** "
            f"| **${cost_summary['estimated_cost_usd']:.4f}** |"
        )
        lines.append("")

    lines += [
        "---",
        "_Generado automáticamente. No es asesoramiento financiero. "
        "Glosario: [GLOSARIO.md](../../GLOSARIO.md)._",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    html_path = report_path[:-3] + ".html"
    try:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(render_html(synthesis, state["run_id"]))
    except Exception as exc:
        logger.warning("[%s] No se pudo generar el informe HTML: %s", state["run_id"], exc)

    synthesis_json_path = (
        report_path[:-3] + "_synthesis.json"
        if report_path.endswith(".md")
        else report_path + "_synthesis.json"
    )
    try:
        with open(synthesis_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {"run_id": state["run_id"], "synthesis": synthesis},
                f, ensure_ascii=False, indent=2, default=str,
            )
    except Exception as exc:
        logger.warning("[%s] No se pudo volcar synthesis JSON: %s", state["run_id"], exc)

    logger.info("[%s] Report saved: %s", state["run_id"], report_path)
    return {"report_path": report_path}


# ============================================================
# Construccion del grafo
# ============================================================
def build_pipeline():
    graph = StateGraph(PipelineState)

    graph.add_node("collect_data", collect_data_node)
    graph.add_node("analyze_stock_fast", analyze_stock_fast_node)
    graph.add_node("select_fundamental", select_fundamental_node)
    graph.add_node("analyze_fundamental", analyze_fundamental_node)
    graph.add_node("merge_analyses", merge_analyses_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("critique", critique_node)
    graph.add_node("risk_mgmt", risk_mgmt_node)
    graph.add_node("generate_report", generate_report_node)

    graph.set_entry_point("collect_data")

    # Etapa 1: fan-out paralelo de Technical + Sentiment sobre todos los stocks
    graph.add_conditional_edges(
        "collect_data",
        fan_out_fast,
        ["analyze_stock_fast", "synthesis"],
    )
    graph.add_edge("analyze_stock_fast", "select_fundamental")

    # Etapa 2: fan-out paralelo de Fundamental solo sobre top-K del embudo
    graph.add_conditional_edges(
        "select_fundamental",
        fan_out_fundamental,
        ["analyze_fundamental", "merge_analyses"],
    )
    graph.add_edge("analyze_fundamental", "merge_analyses")

    graph.add_edge("merge_analyses", "synthesis")
    graph.add_edge("synthesis", "critique")
    graph.add_edge("critique", "risk_mgmt")
    graph.add_edge("risk_mgmt", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()


# ============================================================
# Entrypoint
# ============================================================
def _persist_run_costs(run_id: str, cost_summary: dict) -> None:
    with get_session() as session:
        run = session.query(AgentRun).filter_by(run_id=run_id).first()
        if run:
            run.llm_calls = cost_summary.get("llm_calls", 0)
            run.input_tokens = cost_summary.get("input_tokens", 0)
            run.cached_tokens = cost_summary.get("cached_tokens", 0)
            run.output_tokens = cost_summary.get("output_tokens", 0)
            run.reasoning_tokens = cost_summary.get("reasoning_tokens", 0)
            run.estimated_cost_usd = cost_summary.get("estimated_cost_usd", 0.0)
            run.cost_breakdown_json = json.dumps(cost_summary, ensure_ascii=False)


def run_pipeline(watchlist: dict) -> str:
    """Ejecuta el pipeline completo (solo stocks) y devuelve la ruta del informe."""
    init_db()
    COST_TRACKER.reset()

    run_id = str(uuid.uuid4())
    logger.info("Starting pipeline run: %s", run_id)
    start = datetime.utcnow()

    with get_session() as session:
        session.add(AgentRun(run_id=run_id, status="running"))

    try:
        pipeline = build_pipeline()
        max_parallel = int(os.getenv("MAX_PARALLEL_ANALYSES", "8"))
        result = pipeline.invoke(
            {
                "run_id": run_id,
                "watchlist": watchlist,
                "fast_analyses": [],
                "fundamental_analyses": [],
                "analyses": [],
            },
            config={"recursion_limit": 50, "max_concurrency": max_parallel},
        )

        duration = (datetime.utcnow() - start).total_seconds()
        report_path = result.get("report_path", "")
        cost_summary = COST_TRACKER.summary()

        with get_session() as session:
            run = session.query(AgentRun).filter_by(run_id=run_id).first()
            if run:
                run.status = "completed"
                run.finished_at = datetime.utcnow()
                run.duration_s = duration
                run.report_path = report_path
        _persist_run_costs(run_id, cost_summary)
        checkpoint_db()

        logger.info(
            "Pipeline completed in %.1fs | LLM: %d calls, $%.4f -> %s",
            duration,
            cost_summary.get("llm_calls", 0),
            cost_summary.get("estimated_cost_usd", 0.0),
            report_path,
        )
        return report_path

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        cost_summary = COST_TRACKER.summary()
        with get_session() as session:
            run = session.query(AgentRun).filter_by(run_id=run_id).first()
            if run:
                run.status = "failed"
                run.error = str(exc)[:500]
                run.finished_at = datetime.utcnow()
                run.duration_s = (datetime.utcnow() - start).total_seconds()
        _persist_run_costs(run_id, cost_summary)
        checkpoint_db()
        raise

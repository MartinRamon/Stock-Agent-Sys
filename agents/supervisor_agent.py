"""
Supervisor del pipeline de analisis.

Implementado con LangGraph para paralelismo nativo via Send API.

FLUJO:
  collect_data --(fan-out: 1 Send por activo)--> analyze_stock | analyze_crypto
                                                       |
                                                       v
                                  synthesis --> risk_mgmt --> generate_report --> END

NOTAS TECNICAS:
- Las instancias de agentes son SINGLETON (registry) para no reconfigurar
  LiteLLM/OpenAI en cada Send.
- Si todos los analisis fallan, el pipeline sigue: synthesis recibe lista vacia
  y genera un report con explicacion.
- El Send API garantiza que synthesis solo se ejecuta UNA VEZ tras el fan-in.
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

from agents.critic_agent import CriticAgent
from agents.fundamental_agent import FundamentalAgent
from agents.sentiment_agent import SentimentAgent
from agents.synthesis_agent import SynthesisAgent
from agents.technical_agent import TechnicalAgent
from analysis.crypto_fundamentals import score_crypto_fundamentals
from analysis.indicators import (
    calculate_indicators,
    crypto_ohlcv_to_dataframe,
)
from analysis.followup import build_followup_watch, classify_repeats
from analysis.report_html import render_html
from analysis.risk_manager import (
    apply_critique,
    apply_risk_management,
    compute_sector_exposure,
    enforce_hard_negative_veto,
    enforce_pick_integrity,
)
from collectors.crypto_collector import (
    fetch_crypto_data,
    fetch_crypto_market_chart,
    fetch_crypto_ohlcv,
)
from collectors.derivatives_collector import fetch_funding_oi
from collectors.derivatives_collector import reset_cache as reset_derivatives_cache
from collectors.fundamentals_enricher import enrich_fundamentals
from collectors.narrative_collector import fetch_category_rotation
from collectors.narrative_collector import reset_cache as reset_narrative_cache
from collectors.news_collector import fetch_all_news
from collectors.onchain_collector import fetch_tvl_signal
from collectors.onchain_collector import reset_cache as reset_onchain_cache
from collectors.stock_collector import fetch_benchmark_ohlcv, fetch_stock_data
from screeners.catalyst_screener import (
    find_news_catalysts,
    find_upcoming_earnings,
    merge_catalysts,
)
from collectors.universe_builder import build_stock_universe
from screeners.crypto_screener import screen_crypto
from screeners.stock_screener import screen_stocks
from storage.db import (
    AgentRun,
    CriticVerdict,
    TopPick,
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
    """
    F6: score real de un agente, o None si el agente FALLO.

    Un agente que devuelve {"_error": ...} (LLM caido / JSON invalido) NO debe
    colarse como un 5 neutral en el composite. Devolvemos None para que el
    composite se renormalice sobre los agentes que si respondieron.
    """
    if not isinstance(result, dict) or result.get("_error"):
        return None
    s = result.get("score")
    try:
        return float(s) if s is not None else None
    except (TypeError, ValueError):
        return None


def _weighted_avg(parts: list[tuple]) -> float | None:
    """
    Media ponderada que IGNORA componentes con valor None y renormaliza sobre
    los pesos restantes. Devuelve None si no queda ningun componente valido.

    `parts` = [(valor, peso), ...]. Con pesos que suman 1.0 y todos los valores
    presentes, equivale a la suma ponderada de siempre (comportamiento previo).
    """
    num = 0.0
    wsum = 0.0
    for value, w in parts:
        if value is None or w is None or w <= 0:
            continue
        num += float(value) * float(w)
        wsum += float(w)
    return (num / wsum) if wsum > 0 else None


# ============================================================
# Estado del grafo
# ============================================================
class PipelineState(TypedDict, total=False):
    run_id: str
    watchlist: dict
    raw_stock_data: dict
    raw_crypto_data: list
    raw_news: dict
    catalysts: dict                        # {ticker: {earnings, news_keywords, priority_boost}}
    benchmark_ohlcv: object                # DataFrame del benchmark de equities (SPY/IWM)
    crypto_benchmark_ohlcv: object         # DataFrame de BTC (benchmark de crypto)
    narrative: dict                        # B1: rotacion de narrativas/sector (CoinGecko)
    analyses: Annotated[list, operator.add]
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


def collect_data_node(state: PipelineState) -> dict:
    """
    Pipeline scout:
      1. SCREENING: filtra el universo a 20-30 finalistas (Python puro)
      2. FETCH: descarga datos completos solo de los finalistas (no de 150)
      3. NEWS: noticias del mercado + por ticker finalista + catalizadores
    """
    logger.info("[%s] [SCREENING] Starting small-cap scout...", state["run_id"])
    cfg = state["watchlist"]

    # ---- 1. SCREENING ----
    stock_cfg = cfg.get("stock_screener", {})
    crypto_cfg = cfg.get("crypto_screener", {})

    # Universo DINAMICO (A1/A2): curado estatico + poblacion EDGAR/finviz.
    # Degrada al estatico si no hay identidad SEC ni finviz.
    universe = _load_universe()
    static_stock_universe = (universe.get("stocks_usa") or []) + (universe.get("stocks_europe") or [])
    stock_universe = build_stock_universe(static_stock_universe, stock_cfg)

    # Fuente de precios del screening. Con "polygon", el cache local (grouped
    # daily) permite screenear TODO el universo sin el rate-limit de yfinance;
    # ademas se refresca de forma incremental antes del screen. El market cap
    # (que el grouped-daily no trae) se aplica DIFERIDO sobre los finalistas.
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

    # Con market cap diferido, pedimos un pool MAS GRANDE al screener (el filtro
    # de tamano se aplica luego sobre los finalistas con detalle de yfinance),
    # para que tras filtrar sigan quedando suficientes small-caps.
    max_cand = int(stock_cfg.get("max_candidates", 25))
    if defer_market_cap:
        mult = int(stock_cfg.get("polygon_prefilter_multiple", 3))
        screen_cfg = dict(stock_cfg, max_candidates=max_cand * mult, data_source="polygon")
    else:
        screen_cfg = stock_cfg
    stock_candidates = screen_stocks(stock_universe, screen_cfg)
    crypto_candidates = screen_crypto(crypto_cfg)

    # ---- 2. FETCH datos completos de los finalistas ----
    finalist_tickers = [c.ticker for c in stock_candidates]
    period = cfg.get("analysis", {}).get("period", "6mo")

    logger.info(
        "[%s] [FETCH] Loading detail for %d stocks + %d crypto finalists",
        state["run_id"], len(finalist_tickers), len(crypto_candidates),
    )
    stocks = fetch_stock_data(finalist_tickers, period) if finalist_tickers else {}

    # Market cap DIFERIDO (path polygon): filtra los finalistas al rango small-cap
    # ahora que fetch_stock_data trajo el market_cap real, y trunca al tope. Se
    # respeta el orden por momentum del screener (stock_candidates ya viene asc->desc).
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

    # Enriquecer datos con el resultado del screener (why_passed, momentum_score)
    for cand in stock_candidates:
        if cand.ticker in stocks:
            stocks[cand.ticker]["screener"] = {
                "why_passed": cand.why_passed,
                "momentum_score": cand.momentum_score,
                "volume_spike": cand.volume_spike,
                "pct_from_52w_high": cand.pct_from_52w_high,
            }

    # ---- 3. CRYPTO: ya tenemos los datos del screener, falta enriquecer ----
    # Convertimos CryptoCandidate -> dict estilo CoinGecko para compatibilidad
    cryptos = []
    for cc in crypto_candidates:
        cryptos.append({
            "id": cc.coin_id,
            "symbol": cc.symbol.lower(),
            "name": cc.name,
            "current_price": cc.price,
            "market_cap": cc.market_cap,
            "market_cap_rank": cc.market_cap_rank,
            "total_volume": cc.volume_24h,
            "price_change_percentage_24h_in_currency": cc.change_24h,
            "price_change_percentage_7d_in_currency": cc.change_7d,
            "price_change_percentage_30d_in_currency": cc.change_30d,
            "ath_distance_pct": cc.ath_distance_pct,
            "sparkline_in_7d": {"price": cc.sparkline_7d or []},
            "screener": {
                "why_passed": cc.why_passed,
                "momentum_score": cc.momentum_score,
            },
        })

    # ---- 4. CATALYSTS PRELIMINARES (earnings) ----
    # Hacemos earnings ANTES de pedir noticias para que los tickers con
    # earnings detectados tengan prioridad en la cuota limitada de NewsAPI.
    catalyst_cfg = cfg.get("catalyst_screener", {})
    earnings: dict[str, dict] = {}
    if catalyst_cfg.get("enabled", True):
        earnings = find_upcoming_earnings(
            finalist_tickers,
            days_window=catalyst_cfg.get("earnings_within_days", 7),
        )

    # ---- 5. NEWS ----
    # Pasamos nombres de empresa (mas senal en queries) y prioritarios
    # (tickers con catalyst preliminar nunca quedan fuera de la cuota).
    ticker_names = {
        t: stocks[t]["meta"].get("name", t)
        for t in finalist_tickers
        if t in stocks
    }
    news_max_q = int(catalyst_cfg.get("news_max_queries", 12))
    news = fetch_all_news(
        finalist_tickers,
        [c.coin_id for c in crypto_candidates],
        ticker_names=ticker_names,
        coin_names={c.coin_id: c.name for c in crypto_candidates},
        priority_tickers=set(earnings.keys()),
        max_ticker_queries=news_max_q,
    )

    # ---- 6. NEWS-BASED CATALYSTS ----
    catalysts: dict[str, dict] = {}
    if catalyst_cfg.get("enabled", True):
        news_cats = find_news_catalysts(
            news.get("ticker_specific", {}),
            catalyst_cfg.get("news_keywords", []),
        )
        catalysts = merge_catalysts(earnings, news_cats)

    # ---- 6b. ENRIQUECIMIENTO SEC EDGAR + FINRA (A: datos small-cap) ----
    # Fundamentales fiables (rellena huecos de yfinance via EDGAR companyfacts),
    # short interest autoritativo (FINRA, sin auth) e insiders Form 4 (codigo P
    # = compra de conviccion). Insiders solo para la subset con catalyst (parsear
    # Form 4 es caro). Degrada con elegancia si falta SEC_EDGAR_USER_AGENT.
    insider_cfg = cfg.get("insider", {"enabled": True, "lookback_days": 90})
    if stocks:
        enrich_fundamentals(
            stocks,
            insider_tickers=(list(catalysts.keys())[:15]
                             if insider_cfg.get("enabled", True) else []),
            insider_lookback_days=insider_cfg.get("lookback_days", 90),
        )

    # ---- 6. BENCHMARK para calcular beta/correlacion ----
    # fetch_benchmark_ohlcv: solo velas, sin la llamada .info de fundamentales
    # (el ETF no necesita ratios y .info son varios requests lentos extra).
    bench_ticker = cfg.get("backtesting", {}).get("benchmark", "IWM")
    bench_ohlcv = fetch_benchmark_ohlcv(bench_ticker, period)

    # ---- 6b. BENCHMARK CRYPTO (BTC) para fuerza relativa de alts (F3/A1) ----
    # En crypto TODO se mide contra BTC, no contra el SPY. Una sola descarga
    # que comparten todas las alts del fan-out.
    crypto_bench_ohlcv = None
    if cryptos:
        btc_chart = fetch_crypto_market_chart("bitcoin", days=90)
        if btc_chart and btc_chart.get("prices"):
            df_btc = crypto_ohlcv_to_dataframe(btc_chart)
            if not df_btc.empty:
                crypto_bench_ohlcv = df_btc

    # ---- 6c. NARRATIVA / ROTACION DE SECTOR (B1) ----
    narrative = fetch_category_rotation()

    logger.info(
        "[%s] [DONE] %d stocks, %d cryptos, %d news, %d catalysts",
        state["run_id"], len(stocks), len(cryptos),
        len(news.get("market_general", [])), len(catalysts),
    )

    with get_session() as session:
        run = session.query(AgentRun).filter_by(run_id=state["run_id"]).first()
        if run:
            run.n_stocks = len(stocks)
            run.n_crypto = len(cryptos)
            run.n_news = len(news.get("market_general", []))

    return {
        "raw_stock_data": stocks,
        "raw_crypto_data": cryptos,
        "raw_news": news,
        "catalysts": catalysts,
        "benchmark_ohlcv": bench_ohlcv,
        "crypto_benchmark_ohlcv": crypto_bench_ohlcv,
        "narrative": narrative,
    }


def _resolve_weights(state: PipelineState) -> tuple[dict, dict]:
    """
    Decide los pesos a usar: si hay pesos aprendidos en BD para el asset_type,
    los usa; si no, cae al YAML.
    """
    yaml_stock = state["watchlist"]["analysis"]["weights"]
    yaml_crypto = state["watchlist"]["analysis"]["weights_crypto"]

    stock_w = get_active_weights("stock")
    crypto_w = get_active_weights("crypto")

    # Filtra solo claves numericas (descarta _source)
    stock_active = {k: v for k, v in stock_w.items() if isinstance(v, (int, float))}
    crypto_active = {k: v for k, v in crypto_w.items() if isinstance(v, (int, float))}

    stock_final = stock_active if stock_w.get("_source", "").startswith("learned") else yaml_stock
    crypto_final = crypto_active if crypto_w.get("_source", "").startswith("learned") else yaml_crypto

    logger.info(
        "[%s] Weights -- stock: %s (%s) | crypto: %s (%s)",
        state["run_id"],
        stock_final, stock_w.get("_source", "default"),
        crypto_final, crypto_w.get("_source", "default"),
    )
    return stock_final, crypto_final


def fan_out_analyses(state: PipelineState) -> list[Send]:
    """
    Fan-out: lanza un Send por cada activo. LangGraph los ejecuta en paralelo.

    Ordenamos los Sends por priority_boost del catalyst (DESC). Eso garantiza
    que los tickers con catalyst real (FDA, M&A, earnings inminentes) entren
    en la primera oleada de paralelismo (max_concurrency=8 por defecto), y
    nunca se queden sin LLM por cuello de botella si hay muchas analyses.
    """
    sends: list[Send] = []
    market_news = state["raw_news"]["market_general"]
    stock_weights, crypto_weights = _resolve_weights(state)

    catalysts = state.get("catalysts", {})
    benchmark_ohlcv = state.get("benchmark_ohlcv")

    # Priorizar tickers con catalyst (priority_boost >= 5 -> ya hay senal real)
    stock_items = list(state["raw_stock_data"].items())
    stock_items.sort(
        key=lambda kv: -int(catalysts.get(kv[0], {}).get("priority_boost", 0))
    )

    for ticker, data in stock_items:
        sends.append(
            Send(
                "analyze_stock",
                {
                    "run_id": state["run_id"],
                    "ticker": ticker,
                    "data": data,
                    "news": state["raw_news"]["ticker_specific"].get(ticker, []),
                    "market_news": market_news,
                    "weights": stock_weights,
                    "catalyst": catalysts.get(ticker, {}),
                    "benchmark_ohlcv": benchmark_ohlcv,
                },
            )
        )

    coin_news = state["raw_news"].get("coin_specific", {})
    crypto_general = state["raw_news"].get("crypto_specific", [])
    crypto_benchmark_ohlcv = state.get("crypto_benchmark_ohlcv")
    for coin in state["raw_crypto_data"]:
        # Noticias propias de la moneda + unos pocos titulares cripto generales
        # como contexto (antes todas las monedas compartian el mismo feed).
        per_coin = coin_news.get(coin["id"], []) or []
        sends.append(
            Send(
                "analyze_crypto",
                {
                    "run_id": state["run_id"],
                    "coin": coin,
                    "news": per_coin + crypto_general[:3],
                    "weights": crypto_weights,
                    "crypto_benchmark_ohlcv": crypto_benchmark_ohlcv,
                },
            )
        )

    # Si no hay activos, ir directo a synthesis pasando el state global
    # (Send recibe state LOCAL, no merge con el global, asi que reenviamos campos)
    if not sends:
        logger.warning("[%s] No assets to analyze, skipping fan-out", state["run_id"])
        return [Send("synthesis", {
            "run_id":          state["run_id"],
            "watchlist":       state["watchlist"],
            "raw_news":        state["raw_news"],
            "raw_stock_data":  state["raw_stock_data"],
            "raw_crypto_data": state["raw_crypto_data"],
            "analyses":        [],
        })]

    logger.info("[%s] Fanning out %d analyses", state["run_id"], len(sends))
    return sends


def analyze_stock_node(state: dict) -> dict:
    """Analisis paralelo de una accion (tres agentes secuenciales por activo)."""
    ticker = state["ticker"]
    data = state["data"]
    weights = state["weights"]
    catalyst = state.get("catalyst") or {}
    benchmark_ohlcv = state.get("benchmark_ohlcv")

    logger.info("Analyzing stock: %s", ticker)

    # Indicadores con benchmark para beta + correlacion
    indicators = calculate_indicators(data["ohlcv"], benchmark_df=benchmark_ohlcv)
    price = indicators.get("price") if indicators else None

    # Inyectar info del screener al indicador para que el LLM la vea
    if indicators and "screener" in data:
        indicators["screener_reasons"] = data["screener"].get("why_passed")
        indicators["screener_momentum_score"] = data["screener"].get("momentum_score")

    # Inyectar catalyst en el dict que ve el SentimentAgent
    catalyst_articles: list[dict] = []
    if catalyst.get("earnings"):
        catalyst_articles.append({
            "source": "earnings_calendar",
            "title": f"{ticker} earnings {catalyst['earnings'].get('context', '')}: {catalyst['earnings'].get('earnings_date')}",
            "description": f"Earnings in {catalyst['earnings'].get('days_to')} days",
        })
    for kw in catalyst.get("news_keywords", []):
        catalyst_articles.append({
            "source": "catalyst_match",
            "title": f"News keyword detected: {kw}",
            "description": f"Catalyst-relevant news containing '{kw}'",
        })

    tech = AGENTS.get_technical().analyze(ticker, indicators or {})
    fund = AGENTS.get_fundamental().analyze(ticker, data["fundamentals"], data["meta"])
    # Bug #1: el sentimiento del ticker se alimenta SOLO de contenido propio del
    # ticker -- las noticias reales del ticker PRIMERO y los stubs de catalyst
    # despues. Las noticias macro genericas (market_news) se excluyen: diluian la
    # senal de catalizador hacia neutral y desplazaban los articulos reales dentro
    # del cap de 15 del agente.
    sent = AGENTS.get_sentiment().analyze(
        ticker,
        state["news"] + catalyst_articles,
    )

    # F6: un agente con _error NO entra como 5 neutral. Renormalizamos el
    # composite sobre los agentes que respondieron; si TODOS fallan, el activo
    # se marca como error (no como un pick neutral).
    tech_score = _agent_score(tech)
    fund_score = _agent_score(fund)
    sent_score = _agent_score(sent)

    composite = _weighted_avg([
        (tech_score, weights["technical"]),
        (fund_score, weights["fundamental"]),
        (sent_score, weights["sentiment"]),
    ])
    all_failed = composite is None

    # La recomendacion final deriva del COMPOSITE (los agentes ponderados),
    # no solo del tecnico. Fallback al signal tecnico si el composite no mapea.
    recommendation = (
        "error" if all_failed
        else _signal_from_score(composite) or tech.get("signal", "hold")
    )

    # Confidence agregada: media ponderada (con los pesos del composite) de las
    # confidences de los agentes QUE RESPONDIERON. Default conservador si un
    # agente no reporta confidence (tech 0.55, fund 0.60, sent 0.50).
    conf_w_sent = float(sent.get("confidence") or 0.50)
    conf_parts: list[tuple] = []
    if tech_score is not None:
        conf_parts.append((float(tech.get("confidence") or 0.55), weights["technical"]))
    if fund_score is not None:
        conf_parts.append((float(fund.get("confidence") or 0.60), weights["fundamental"]))
    if sent_score is not None:
        conf_parts.append((conf_w_sent, weights["sentiment"]))
    aggregated_conf = _weighted_avg(conf_parts) or 0.0
    # Bonus si los agentes que respondieron coinciden en signal (alineamiento).
    # Bug #6: derivar las 3 senales del MISMO mapeo score->signal para comparar en
    # la misma escala (antes el tecnico aportaba su signal-string cruda del LLM y
    # fund/sent venian del score: escalas no alineadas que disparaban el bonus de
    # forma inconsistente y sesgaban la confianza al alza).
    sigs = [_signal_from_score(tech_score), _signal_from_score(fund_score), _signal_from_score(sent_score)]
    if len(set(s for s in sigs if s)) == 1 and sigs[0] in ("strong_buy", "buy", "strong_sell", "sell"):
        aggregated_conf = min(1.0, aggregated_conf + 0.07)
    aggregated_conf = max(0.0, min(1.0, aggregated_conf))

    analysis = {
        "ticker":            ticker,
        "asset_type":        "stock",
        "name":              data["meta"].get("name", ticker),
        "sector":            data["meta"].get("sector"),
        "currency":          data["meta"].get("currency"),
        # ATR% para el sizing determinista del risk layer (stop = -k*ATR%).
        "atr_pct_of_price":  (indicators or {}).get("atr_pct_of_price"),
        "composite_score":   round(composite, 2) if composite is not None else None,
        "technical_score":   tech.get("score"),
        "fundamental_score": fund.get("score"),
        "sentiment_score":   sent.get("score"),
        "recommendation":    recommendation,
        "confidence":        round(aggregated_conf, 3),
        "sentiment_confidence": round(conf_w_sent, 3),
        "technical_data":    tech,
        "fundamental_data":  fund,
        "sentiment_data":    sent,
        "price":             price,
    }
    if all_failed:
        analysis["_error"] = "all_agents_failed"

    save_analysis(state["run_id"], ticker, "stock", analysis, price=price)

    # Alerta si confianza alta y recomendacion fuerte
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

    return {"analyses": [analysis]}


def analyze_crypto_node(state: dict) -> dict:
    """
    Analisis paralelo de una crypto. Tres componentes:
      - Tecnico (LLM)        : indicadores + fuerza relativa vs BTC + derivados.
      - Fundamental (Python) : tokenomics deterministico (TVL + dilucion).
      - Sentimiento (LLM)    : catalizadores/narrativa cripto.
    """
    coin = state["coin"]
    coin_id = coin["id"]
    weights = state["weights"]
    btc_ohlcv = state.get("crypto_benchmark_ohlcv")

    logger.info("Analyzing crypto: %s", coin_id)

    # Preferimos /market_chart (con volumen) sobre /ohlc para tener volume_z_score,
    # OBV y VWAP utilizables. Si market_chart falla por rate-limit o auth, caemos
    # al endpoint /ohlc legacy (sin volumen pero cubre indicadores de precio).
    chart = fetch_crypto_market_chart(coin_id, days=90)
    if chart and chart.get("prices"):
        df = crypto_ohlcv_to_dataframe(chart)
    else:
        ohlcv_raw = fetch_crypto_ohlcv(coin_id, days=90)
        df = crypto_ohlcv_to_dataframe(ohlcv_raw)

    # F3+A1: BTC como benchmark -> beta_vs_btc / corr_vs_btc / rel_strength_vs_btc_pct.
    indicators = (
        calculate_indicators(df, benchmark_df=btc_ohlcv, benchmark_label="btc")
        if not df.empty else {}
    )

    # Enriquecer con metricas de CoinGecko
    if indicators:
        indicators["price_change_24h"] = coin.get("price_change_percentage_24h_in_currency")
        indicators["price_change_7d"]  = coin.get("price_change_percentage_7d_in_currency")
        indicators["price_change_30d"] = coin.get("price_change_percentage_30d_in_currency")
        indicators["ath_distance_pct"] = coin.get("ath_distance_pct")
        indicators["market_cap_rank"]  = coin.get("market_cap_rank")
        indicators["total_volume"]     = coin.get("total_volume")

        # A2: funding rate + open interest (perp USDT via ccxt; degrada si falta).
        deriv = fetch_funding_oi(coin.get("symbol", ""))
        if deriv.get("perp_available"):
            indicators["funding_rate"]                 = deriv.get("funding_rate")
            indicators["funding_rate_annualized_pct"]  = deriv.get("funding_rate_annualized_pct")
            indicators["open_interest_usd"]            = deriv.get("open_interest_usd")
            indicators["positioning_signal"]           = deriv.get("positioning_signal")

    # A3+A5: fundamental crypto DETERMINISTICO (TVL momentum + valoracion + dilucion).
    # Reemplaza la antigua constante `fund_score = 5` por una senal real.
    tvl_signal = fetch_tvl_signal(coin_id)
    fund = score_crypto_fundamentals(coin, tvl_signal)

    tech = AGENTS.get_technical().analyze(coin_id, indicators or {}, asset_type="crypto")
    sent = AGENTS.get_sentiment().analyze(coin_id, state["news"], asset_type="crypto")

    # F2 + F6: el fundamental crypto ahora lleva senal real, asi que entra al
    # composite ponderado como en equities (no mas hack del 5 plano). Los agentes
    # LLM que fallan (_error) se renormalizan fuera del composite.
    tech_score = _agent_score(tech)
    sent_score = _agent_score(sent)
    fund_score = fund.get("score")  # deterministico, siempre presente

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

    # Confidence agregada sobre los componentes con senal.
    conf_w_sent = float(sent.get("confidence") or 0.50)
    conf_parts: list[tuple] = [(float(fund.get("confidence") or 0.50), weights["fundamental"])]
    if tech_score is not None:
        conf_parts.append((float(tech.get("confidence") or 0.55), weights["technical"]))
    if sent_score is not None:
        conf_parts.append((conf_w_sent, weights["sentiment"]))
    aggregated_conf = _weighted_avg(conf_parts) or 0.0
    # Bug #6: misma correccion que en equities -- alineamiento derivado del score.
    sigs = [_signal_from_score(tech_score), _signal_from_score(sent_score), _signal_from_score(fund_score)]
    if len(set(s for s in sigs if s)) == 1 and sigs[0] in ("strong_buy", "buy", "strong_sell", "sell"):
        aggregated_conf = min(1.0, aggregated_conf + 0.07)
    aggregated_conf = max(0.0, min(1.0, aggregated_conf))

    price = coin.get("current_price")
    analysis = {
        "ticker":            coin_id,
        "asset_type":        "crypto",
        "name":              coin.get("name", coin_id),
        # ATR% para el sizing determinista del risk layer (stop = -k*ATR%).
        "atr_pct_of_price":  (indicators or {}).get("atr_pct_of_price"),
        "composite_score":   round(composite, 2) if composite is not None else None,
        "technical_score":   tech.get("score"),
        "fundamental_score": fund_score,
        "sentiment_score":   sent.get("score"),
        "recommendation":    recommendation,
        "confidence":        round(aggregated_conf, 3),
        "sentiment_confidence": round(conf_w_sent, 3),
        "technical_data":    tech,
        "fundamental_data":  fund,
        "sentiment_data":    sent,
        "price":             price,
    }
    if all_failed:
        analysis["_error"] = "all_agents_failed"

    save_analysis(state["run_id"], coin_id, "crypto", analysis, price=price)
    return {"analyses": [analysis]}


def synthesis_node(state: PipelineState) -> dict:
    logger.info(
        "[%s] Synthesizing %d analyses with the synthesis agent...",
        state["run_id"],
        len(state.get("analyses", [])),
    )

    analyses = state.get("analyses", [])
    top_n = state["watchlist"]["analysis"].get("top_n_results", 10)
    market_news = state.get("raw_news", {}).get("market_general", [])
    narrative_summary = (state.get("narrative") or {}).get("summary", "")

    if not analyses:
        result = {
            "market_context": "No se pudo recopilar ningun activo en este run.",
            "top_picks": [],
            "assets_to_avoid": [],
            "avoid_reasoning": "",
            "portfolio_note": "Revisar conectividad y API keys.",
            "macro_regime": "mixed",
        }
        return {"synthesis_result": result}

    result = AGENTS.get_synthesis().synthesize(
        analyses, market_news, top_n=top_n, narrative_context=narrative_summary,
    )

    # La persistencia de top_picks se hace en risk_mgmt_node (Block C), DESPUES de
    # validar/ajustar los numeros: asi el TopPick que alimenta al backtester refleja
    # los stops/targets/sizing ya saneados, no la propuesta cruda del LLM.
    return {"synthesis_result": result}


def critique_node(state: PipelineState) -> dict:
    """
    Pre-mortem adversarial (produccion 2026-07): un modelo de OTRA familia
    revisa el top provisional de synthesis y emite keep|trim|veto por pick.
    Los veredictos se guardan en synthesis_result['_critique'] y los aplica
    DETERMINISTICAMENTE risk_mgmt_node (solo pueden degradar).
    Si el critico falla, el pipeline sigue sin critica (degradacion elegante).
    """
    result = state.get("synthesis_result", {})
    picks = result.get("top_picks") or []
    crit_cfg = state["watchlist"].get("analysis", {}).get("critique", {}) or {}
    if not picks or not crit_cfg.get("enabled", True):
        return {"synthesis_result": result}

    analyses = state.get("analyses", [])
    by_ticker = {a.get("ticker"): a for a in analyses}
    pick_analyses = [by_ticker[p["ticker"]] for p in picks
                     if p.get("ticker") in by_ticker]

    logger.info(
        "[%s] Critique: pre-mortem de %d picks con critic-agent...",
        state["run_id"], len(picks),
    )
    verdicts = AGENTS.get_critic().review(picks, pick_analyses)

    if not isinstance(verdicts, dict) or verdicts.get("_error"):
        logger.warning(
            "[%s] Critico no disponible (%s); el run sigue SIN pre-mortem",
            state["run_id"],
            (verdicts or {}).get("_error", "respuesta invalida"),
        )
        result["_critique"] = {"_error": (verdicts or {}).get("_error", "invalid")}
        return {"synthesis_result": result}

    result["_critique"] = verdicts
    n_veto = sum(1 for v in verdicts.get("verdicts", [])
                 if str(v.get("verdict", "")).lower() == "veto")
    n_trim = sum(1 for v in verdicts.get("verdicts", [])
                 if str(v.get("verdict", "")).lower() == "trim")
    logger.info(
        "[%s] Critique: %d veredictos (%d veto, %d trim)",
        state["run_id"], len(verdicts.get("verdicts", [])), n_veto, n_trim,
    )

    # Scorecard (Fase 1): persistir los veredictos para poder medir el
    # hit-rate del critico contra shadow_results (¿los vetados rinden peor?).
    # El ticker se canonicaliza al del analysis (el LLM puede alterar mayus/
    # minus en ids de crypto y romperia el join del scorecard).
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
    Block C: capa de gestion de riesgo DETERMINISTA (sin LLM).

    Toma los top_picks de Opus, los valida/ajusta contra reglas duras de portafolio
    (stops, targets, sizing, asimetria, caps sectorial y bruto) y SOLO ENTONCES los
    persiste como TopPick. Asi el backtester y el informe usan numeros ya saneados.
    """
    result = state.get("synthesis_result", {})
    picks = result.get("top_picks") or []
    if not picks:
        return {"synthesis_result": result}

    analyses = state.get("analyses", [])
    price_map  = {a["ticker"]: a.get("price") for a in analyses}
    type_map   = {a["ticker"]: a.get("asset_type") for a in analyses}
    sector_map = {a["ticker"]: a.get("sector") for a in analyses}
    risk_cfg = state["watchlist"].get("risk", {})

    # Trazabilidad: conservar la propuesta CRUDA de Opus antes de cualquier
    # ajuste determinista (se persiste junto al informe en generate_report).
    result["_top_picks_raw_llm"] = copy.deepcopy(picks)

    # Gate de integridad determinista: descarta tickers alucinados/_error/
    # composite < 5 y restaura el composite calculado por el pipeline.
    picks, integrity_adj = enforce_pick_integrity(picks, analyses)

    # Veto determinista por catalizadores negativos duros CONFIRMADOS
    # (dilucion, going concern, SEC investigation, hack...). Solo quita.
    veto_adj: list[str] = []
    if risk_cfg.get("hard_negative_veto", True):
        picks, veto_adj = enforce_hard_negative_veto(picks, analyses)

    # Veredictos del critico adversarial (critique_node): veto -> fuera,
    # trim -> el sizing reduce por trim_factor. Solo pueden degradar.
    crit = result.get("_critique") or {}
    crit_adj: list[str] = []
    if isinstance(crit, dict) and crit.get("verdicts"):
        picks, crit_adj = apply_critique(picks, crit["verdicts"])

    # Sizing determinista: stop anclado a ATR + riesgo fijo por operacion.
    atr_map = {a["ticker"]: a.get("atr_pct_of_price") for a in analyses}
    kept, adjustments = apply_risk_management(picks, sector_map, risk_cfg, atr_map=atr_map)
    adjustments = integrity_adj + veto_adj + crit_adj + adjustments
    result["top_picks"] = kept
    result["sector_exposure"] = compute_sector_exposure(kept, sector_map)
    if adjustments:
        result["risk_adjustments"] = adjustments
        logger.info(
            "[%s] Risk layer: %d picks tras validacion (%d ajustes).",
            state["run_id"], len(kept), len(adjustments),
        )
        for adj in adjustments:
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
            # Sin precio de entrada valido no se puede backtestear el pick
            # (provocaria divisiones por cero / returns absurdos que
            # contaminan el auto-reweighting). Lo saltamos y avisamos.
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

            # Construir reasoning incluyendo position size, asymmetry y setup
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
                    asset_type=type_map.get(ticker, "stock"),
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

            # Alerta si confidence muy alta
            if pick.get("confidence", 0) >= ALERT_CONFIDENCE_THRESHOLD:
                save_alert(
                    state["run_id"],
                    ticker,
                    severity="info",
                    title=f"HIGH CONFIDENCE PICK: {ticker} (#{pick.get('rank')})",
                    message=pick.get("entry_rationale", "")[:500],
                )

    return {"synthesis_result": result}


# Etiquetas legibles para el informe (Ajuste 2: output user-friendly).
_REC_ES = {
    "strong_buy": "COMPRA FUERTE", "buy": "COMPRA", "hold": "MANTENER",
    "sell": "VENTA", "strong_sell": "VENTA FUERTE", "error": "ERROR",
}


def _semaforo(score) -> str:
    """Emoji semaforo segun el composite (0-10)."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "⚪"
    return "🟢" if s >= 6.5 else "🟡" if s >= 4.0 else "🔴"


def generate_report_node(state: PipelineState) -> dict:
    """Genera el informe en Markdown (legible) y en HTML visual (Ajuste 2)."""
    report_dir = os.getenv("REPORTS_DIR", "outputs/reports")
    os.makedirs(report_dir, exist_ok=True)

    date_str = datetime.now().strftime("%Y-%m-%d_%H%M")
    report_path = os.path.join(report_dir, f"{date_str}_analysis.md")

    synthesis = state.get("synthesis_result", {})
    picks = synthesis.get("top_picks", [])

    # Veredictos del critico por ticker (para mostrarlos junto a cada pick).
    critic_by_ticker: dict = {}
    for v in ((synthesis.get("_critique") or {}).get("verdicts") or []):
        if isinstance(v, dict) and v.get("ticker"):
            critic_by_ticker[str(v["ticker"]).upper()] = v

    # Seguimiento entre runs (etiquetar, NO suprimir): un ticker ya senalado
    # recientemente no se re-presenta como "nueva idea" (evita duplicar compra
    # por inercia), y los picks previos que hoy no repiten se listan con su
    # estado actual (senal de mantenimiento/salida para posiciones abiertas).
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
        f"# Informe del scout small-cap -- {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        "",
        f"**Régimen de mercado:** {synthesis.get('macro_regime', 'N/A')} | "
        f"**Ideas seleccionadas:** {len(picks)} | "
        f"**Activos analizados:** {len(state.get('analyses', []))}",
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
            f"| Composite | Confianza | Asimetría | Tamaño | Horizonte | Setup |",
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

    # Resumen de exposicion sectorial
    if synthesis.get("sector_exposure"):
        lines += ["## Exposición por sector", ""]
        for sector, pct in synthesis["sector_exposure"].items():
            lines.append(f"- {sector}: {pct}%")
        lines.append("")

    # Ajustes aplicados por la capa de gestion de riesgo (Block C)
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
        "---",
        "_Generado automáticamente. No es asesoramiento financiero. "
        "Glosario: [GLOSARIO.md](../../GLOSARIO.md)._",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Informe HTML visual (mismo contenido, formato tarjetas). No debe romper el
    # run si falla: el .md es el canonico.
    html_path = report_path[:-3] + ".html"
    try:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(render_html(synthesis, state["run_id"]))
    except Exception as exc:
        logger.warning("[%s] No se pudo generar el informe HTML: %s", state["run_id"], exc)

    # Trazabilidad: volcado completo de la sintesis (propuesta cruda del LLM en
    # _top_picks_raw_llm + picks finales tras el risk gate + ajustes aplicados).
    # Sin esto, la decision de Opus no quedaba registrada en ninguna parte y el
    # informe era inauditables a posteriori.
    synthesis_json_path = report_path[:-3] + "_synthesis.json" \
        if report_path.endswith(".md") else report_path + "_synthesis.json"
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
    graph.add_node("analyze_stock", analyze_stock_node)
    graph.add_node("analyze_crypto", analyze_crypto_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("critique", critique_node)
    graph.add_node("risk_mgmt", risk_mgmt_node)
    graph.add_node("generate_report", generate_report_node)

    graph.set_entry_point("collect_data")

    # Fan-out paralelo: send.py decide a cuantos analyze_* enviar
    graph.add_conditional_edges(
        "collect_data",
        fan_out_analyses,
        ["analyze_stock", "analyze_crypto", "synthesis"],
    )

    # Convergencia: ambos tipos van a synthesis (LangGraph deduplica)
    graph.add_edge("analyze_stock", "synthesis")
    graph.add_edge("analyze_crypto", "synthesis")
    # Pre-mortem adversarial (otra familia de modelos) sobre el top provisional.
    graph.add_edge("synthesis", "critique")
    # Block C: gate de riesgo determinista entre la critica y el informe.
    graph.add_edge("critique", "risk_mgmt")
    graph.add_edge("risk_mgmt", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()


# ============================================================
# Entrypoint
# ============================================================
def run_pipeline(watchlist: dict) -> str:
    """Ejecuta el pipeline completo y devuelve la ruta del informe."""
    init_db()

    run_id = str(uuid.uuid4())
    logger.info("Starting pipeline run: %s", run_id)
    start = datetime.utcnow()

    # Los collectors de funding/TVL/narrativa cachean por PROCESO. En modo
    # scheduler el proceso vive dias: sin este reset, cada run posterior al
    # primero consumiria datos del dia anterior como si fueran frescos.
    reset_derivatives_cache()
    reset_onchain_cache()
    reset_narrative_cache()

    with get_session() as session:
        session.add(AgentRun(run_id=run_id, status="running"))

    try:
        pipeline = build_pipeline()
        # Configurable: paralelismo del LangGraph runtime
        max_parallel = int(os.getenv("MAX_PARALLEL_ANALYSES", "8"))
        result = pipeline.invoke(
            {
                "run_id": run_id,
                "watchlist": watchlist,
                "analyses": [],
            },
            config={"recursion_limit": 50, "max_concurrency": max_parallel},
        )

        duration = (datetime.utcnow() - start).total_seconds()
        report_path = result.get("report_path", "")

        with get_session() as session:
            run = session.query(AgentRun).filter_by(run_id=run_id).first()
            if run:
                run.status = "completed"
                run.finished_at = datetime.utcnow()
                run.duration_s = duration
                run.report_path = report_path

        logger.info("Pipeline completed in %.1fs -> %s", duration, report_path)
        return report_path

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        with get_session() as session:
            run = session.query(AgentRun).filter_by(run_id=run_id).first()
            if run:
                run.status = "failed"
                run.error = str(exc)[:500]
                run.finished_at = datetime.utcnow()
                run.duration_s = (datetime.utcnow() - start).total_seconds()
        raise

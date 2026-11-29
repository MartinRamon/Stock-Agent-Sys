"""
Analitica del rendimiento del seleccionador.

Calcula las metricas que importan para responder:
  "Las recomendaciones del sistema, *en agregado*, baten al mercado?"

Metricas:
  - Win rate global y por horizonte (% de picks con return > 0)
  - Return medio + std
  - Alpha medio vs benchmark (SPY)
  - Sharpe del seleccionador (anualizado, asumiendo rotacion segun horizonte)
  - Hit rate de target/stop-loss propuestos por Opus
  - Correlacion entre cada score parcial y el outcome (Spearman, de rangos)
  - Calibracion de la confidence (reliability buckets)
  - Auto-reweight: nuevos pesos del composite score basados en correlaciones

Todo en Python puro. No usa LLM.
"""
from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy import and_

from storage.db import (
    AgentRun,
    AssetAnalysis,
    BacktestResult,
    CriticVerdict,
    ShadowResult,
    TopPick,
    get_session,
    save_weights,
)

logger = logging.getLogger(__name__)

DEFAULT_HORIZON = 30        # horizonte canonico para calibracion y reweight
# Umbral minimo de picks para confiar en los pesos aprendidos. 100 (antes 20):
# con n=20 una Spearman de +-0.3 es indistinguible de ruido, y el forecast
# combination puzzle (pesos estimados con muestra corta pierden contra pesos
# fijos razonables) recomienda no aprender pesos hasta tener muestra real.
MIN_SAMPLE_REWEIGHT = 100
WEIGHT_FLOOR = 0.10         # ningun agente baja de este peso (evita matar uno por mala racha)


# ============================================================
# Estructuras
# ============================================================
@dataclass
class HorizonStats:
    horizon: int
    n: int
    win_rate: float
    mean_return: float
    std_return: float
    mean_alpha: Optional[float]
    sharpe: Optional[float]
    sortino: Optional[float]            # solo penaliza volatilidad negativa
    hit_target_rate: float
    hit_stop_rate: float
    homerun_rate: float                 # % picks con return >= 30%
    disaster_rate: float                # % picks con return <= -25%
    winner_loser_ratio: Optional[float] # avg_winner / abs(avg_loser)
    max_drawdown: Optional[float]       # portafolio simulado equally-weighted
    median_return: float


@dataclass
class AgentContribution:
    agent: str                  # 'technical' | 'fundamental' | 'sentiment'
    n: int
    correlation: Optional[float]
    mean_score_in_winners: Optional[float]
    mean_score_in_losers: Optional[float]


@dataclass
class CalibrationBucket:
    bucket_label: str           # ej. "0.70-0.80"
    confidence_low: float
    confidence_high: float
    n: int
    win_rate: float
    mean_return: float


@dataclass
class PerformanceReport:
    total_picks: int
    backtested_picks: int
    by_horizon: list[HorizonStats] = field(default_factory=list)
    agent_contributions: list[AgentContribution] = field(default_factory=list)
    calibration: list[CalibrationBucket] = field(default_factory=list)
    best_picks: list[dict] = field(default_factory=list)
    worst_picks: list[dict] = field(default_factory=list)
    suggested_weights: dict = field(default_factory=dict)


# ============================================================
# Helpers estadisticos
# ============================================================
def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 3)


def _rank(xs: list[float]) -> list[float]:
    """Rangos 1-based con promedio en empates (ties comparten la media de sus posiciones)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> Optional[float]:
    """
    Correlacion de rangos (Spearman): robusta a outliers y capta relaciones
    monotonas no lineales. Es Pearson aplicado sobre los rangos.

    Para small-cap esto importa: un solo homerun (+200%) dominaba la Pearson y
    distorsionaba el peso del agente; sobre rangos cuenta como "el mejor return",
    no como un valor 10x.
    """
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    return _pearson(_rank(xs), _rank(ys))


def _stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# ============================================================
# Computo principal
# ============================================================
def _portfolio_max_drawdown(returns: list[float]) -> Optional[float]:
    """
    Max drawdown de un portafolio simulado que apuesta equally-weighted en
    todos los picks secuencialmente, asumiendo que se ejecutan en serie.
    Devuelve el peor drawdown en %.
    """
    if not returns:
        return None
    equity = 100.0
    peak = equity
    max_dd = 0.0
    for r in returns:
        equity *= 1 + r / 100
        if equity > peak:
            peak = equity
        dd = (equity - peak) / peak * 100
        if dd < max_dd:
            max_dd = dd
    return round(max_dd, 2)


def _sortino(returns: list[float], periods_per_year: float) -> Optional[float]:
    """Sortino: como Sharpe pero penaliza solo desviacion negativa."""
    if len(returns) < 3:
        return None
    mean = sum(returns) / len(returns)
    downside = [r for r in returns if r < 0]
    if not downside:
        # Bug #5: sin retornos negativos la desviacion a la baja es 0 -> Sortino
        # es "infinito". Antes devolviamos None y el horizonte desaparecia del
        # informe como si no hubiera datos. Reportamos un tope alto (sin downside
        # = excelente) si el retorno medio es positivo; 0.0 si es plano.
        return 99.99 if mean > 0 else 0.0
    down_std = math.sqrt(sum(r ** 2 for r in downside) / len(returns))
    if down_std == 0:
        return None
    return round((mean / down_std) * math.sqrt(periods_per_year), 2)


def compute_horizon_stats(asset_type: Optional[str] = None) -> list[HorizonStats]:
    """Estadisticas por horizonte (7/14/30/60/90 dias) con metricas scout."""
    results: list[HorizonStats] = []
    with get_session() as session:
        q = session.query(BacktestResult, TopPick).join(
            TopPick, BacktestResult.pick_id == TopPick.id
        )
        if asset_type:
            q = q.filter(TopPick.asset_type == asset_type)
        all_rows = q.all()

    if not all_rows:
        return []

    # Cargar thresholds del YAML
    try:
        import yaml
        with open("config/watchlist.yaml", "r", encoding="utf-8") as f:
            bt_cfg = yaml.safe_load(f).get("backtesting", {})
        homerun_th = bt_cfg.get("homerun_threshold_pct", 30.0)
        disaster_th = bt_cfg.get("disaster_threshold_pct", -25.0)
    except Exception:
        homerun_th, disaster_th = 30.0, -25.0

    by_h: dict[int, list[tuple[BacktestResult, TopPick]]] = {}
    for br, pick in all_rows:
        by_h.setdefault(br.horizon_days or DEFAULT_HORIZON, []).append((br, pick))

    for h in sorted(by_h):
        rows = by_h[h]
        rets = [br.return_pct for br, _ in rows if br.return_pct is not None]
        if not rets:
            continue
        alphas = [br.alpha_pct for br, _ in rows if br.alpha_pct is not None]
        wins = [r for r in rets if r > 0]
        # Perdedores ESTRICTOS (< 0): el breakeven (=0) no es perdida; incluirlo
        # acercaba avg_loser a 0 e inflaba artificialmente el winner_loser_ratio.
        losses = [r for r in rets if r < 0]
        win_rate = round(len(wins) / len(rets) * 100, 1)
        mean_ret = round(sum(rets) / len(rets), 2)
        # Mediana real (promedia los dos centrales si n es par); antes
        # sorted(rets)[n//2] devolvia el elemento superior con n par.
        median_ret = round(statistics.median(rets), 2)
        std_ret = _stdev(rets)
        mean_alpha = round(sum(alphas) / len(alphas), 2) if alphas else None

        periods_per_year = 252 / h
        sharpe = round((mean_ret / std_ret) * math.sqrt(periods_per_year), 2) if std_ret > 0 else None
        sortino = _sortino(rets, periods_per_year)

        hit_target = sum(1 for br, _ in rows if br.hit_target) / len(rows) * 100
        hit_stop = sum(1 for br, _ in rows if br.hit_stop_loss) / len(rows) * 100

        homeruns = sum(1 for r in rets if r >= homerun_th)
        disasters = sum(1 for r in rets if r <= disaster_th)

        avg_winner = sum(wins) / len(wins) if wins else 0
        avg_loser = sum(losses) / len(losses) if losses else 0
        wl_ratio = round(avg_winner / abs(avg_loser), 2) if avg_loser < 0 else None

        # Max drawdown del portafolio simulado en orden cronologico
        ordered_rets = [r.return_pct for r, _ in sorted(rows, key=lambda x: x[1].picked_at)]
        max_dd = _portfolio_max_drawdown(ordered_rets)

        results.append(HorizonStats(
            horizon=h,
            n=len(rets),
            win_rate=win_rate,
            mean_return=mean_ret,
            std_return=round(std_ret, 2),
            mean_alpha=mean_alpha,
            sharpe=sharpe,
            sortino=sortino,
            hit_target_rate=round(hit_target, 1),
            hit_stop_rate=round(hit_stop, 1),
            homerun_rate=round(homeruns / len(rets) * 100, 1),
            disaster_rate=round(disasters / len(rets) * 100, 1),
            winner_loser_ratio=wl_ratio,
            max_drawdown=max_dd,
            median_return=median_ret,
        ))

    return results


def compute_agent_contributions(
    horizon: int = DEFAULT_HORIZON,
    asset_type: Optional[str] = None,
    source: str = "auto",
) -> list[AgentContribution]:
    """
    Mide cuanto predice cada agente el rendimiento real.
    Correlacion Spearman (de rangos) entre el score parcial (tech/fund/sent) y el
    return a `horizon` dias. Spearman es robusta a los outliers de small-cap.

    `source` (Fase 1, produccion 2026-07):
      - "shadow": retornos forward de TODOS los analizados (shadow_results).
        Es la muestra DESCENSURADA: medir la correlacion solo sobre los picks
        elegidos restringe el rango de scores (el selector ya filtro) y sesga
        la correlacion. Ademas es ~10x mas muestra por dia.
      - "picks": comportamiento historico (solo top picks backtesteados).
      - "auto": shadow si hay datos; si no, picks.
    """
    rows: list = []
    if source in ("auto", "shadow"):
        with get_session() as session:
            q = (
                session.query(AssetAnalysis, ShadowResult)
                .join(ShadowResult, ShadowResult.analysis_id == AssetAnalysis.id)
                .filter(ShadowResult.horizon_days == horizon)
            )
            if asset_type:
                q = q.filter(AssetAnalysis.asset_type == asset_type)
            rows = [(a, s, None) for a, s in q.all()]
        if rows:
            logger.info(
                "Agent contributions: fuente shadow (n=%d, muestra descensurada)",
                len(rows),
            )
    if not rows and source in ("auto", "picks"):
        with get_session() as session:
            q = (
                session.query(AssetAnalysis, BacktestResult, TopPick)
                .join(TopPick, and_(
                    TopPick.run_id == AssetAnalysis.run_id,
                    TopPick.ticker == AssetAnalysis.ticker,
                ))
                .join(BacktestResult, BacktestResult.pick_id == TopPick.id)
                .filter(BacktestResult.horizon_days == horizon)
            )
            if asset_type:
                q = q.filter(TopPick.asset_type == asset_type)
            rows = q.all()

    if len(rows) < 3:
        return []

    agents = ["technical", "fundamental", "sentiment"]
    out: list[AgentContribution] = []

    for agent in agents:
        score_field = f"{agent}_score"
        scores: list[float] = []
        rets: list[float] = []
        winners_scores: list[float] = []
        losers_scores: list[float] = []
        for analysis, br, _pick in rows:
            score = getattr(analysis, score_field, None)
            if score is None or br.return_pct is None:
                continue
            scores.append(float(score))
            rets.append(float(br.return_pct))
            if br.return_pct > 0:
                winners_scores.append(float(score))
            else:
                losers_scores.append(float(score))

        corr = _spearman(scores, rets)
        out.append(AgentContribution(
            agent=agent,
            n=len(scores),
            correlation=corr,
            mean_score_in_winners=round(sum(winners_scores) / len(winners_scores), 2)
                if winners_scores else None,
            mean_score_in_losers=round(sum(losers_scores) / len(losers_scores), 2)
                if losers_scores else None,
        ))

    return out


def compute_calibration(
    horizon: int = DEFAULT_HORIZON,
    buckets: Optional[list[tuple[float, float]]] = None,
    asset_type: Optional[str] = None,
) -> list[CalibrationBucket]:
    """
    Reliability diagram: agrupa picks por confidence y calcula win-rate de cada grupo.
    Un sistema bien calibrado tiene win_rate ~= midpoint del bucket.
    """
    buckets = buckets or [
        (0.0, 0.5),
        (0.5, 0.6),
        (0.6, 0.7),
        (0.7, 0.8),
        (0.8, 0.9),
        (0.9, 1.01),
    ]

    with get_session() as session:
        q = (
            session.query(BacktestResult, TopPick)
            .join(TopPick, BacktestResult.pick_id == TopPick.id)
            .filter(BacktestResult.horizon_days == horizon)
        )
        if asset_type:
            q = q.filter(TopPick.asset_type == asset_type)
        rows = q.all()

    if not rows:
        return []

    out: list[CalibrationBucket] = []
    for low, high in buckets:
        picks_in = [
            (br, p) for br, p in rows
            if p.confidence is not None and low <= p.confidence < high
        ]
        if not picks_in:
            continue
        rets = [br.return_pct for br, _ in picks_in]
        wins = sum(1 for r in rets if r > 0)
        out.append(CalibrationBucket(
            bucket_label=f"{low:.2f}-{high:.2f}",
            confidence_low=low,
            confidence_high=high,
            n=len(picks_in),
            win_rate=round(wins / len(picks_in) * 100, 1),
            mean_return=round(sum(rets) / len(rets), 2),
        ))
    return out


def top_bottom_picks(
    horizon: int = DEFAULT_HORIZON,
    k: int = 5,
    asset_type: Optional[str] = None,
) -> tuple[list[dict], list[dict]]:
    """Mejores y peores k picks por return a `horizon` dias."""
    with get_session() as session:
        q = (
            session.query(BacktestResult, TopPick)
            .join(TopPick, BacktestResult.pick_id == TopPick.id)
            .filter(BacktestResult.horizon_days == horizon)
        )
        if asset_type:
            q = q.filter(TopPick.asset_type == asset_type)
        rows = q.all()

    def fmt(br, p):
        return {
            "ticker": p.ticker,
            "picked_at": p.picked_at.strftime("%Y-%m-%d"),
            "confidence": p.confidence,
            "composite_score": p.composite_score,
            "return_pct": br.return_pct,
            "alpha_pct": br.alpha_pct,
        }

    sorted_rows = sorted(rows, key=lambda x: x[0].return_pct or 0, reverse=True)
    best = [fmt(br, p) for br, p in sorted_rows[:k]]
    worst = [fmt(br, p) for br, p in sorted_rows[-k:][::-1]]
    return best, worst


# ============================================================
# Scorecard del critico + valor de la seleccion (Fase 1, via shadow)
# ============================================================
def _aggregate_verdicts(rows) -> list[dict]:
    """Agrega (verdict, return_pct) -> stats por veredicto. Funcion pura."""
    by: dict = {}
    for verdict, ret in rows:
        if ret is None:
            continue
        by.setdefault(str(verdict).lower(), []).append(float(ret))
    out: list[dict] = []
    for v in ("keep", "trim", "veto"):
        rets = by.get(v) or []
        if rets:
            out.append({
                "verdict": v,
                "n": len(rets),
                "mean_return": round(sum(rets) / len(rets), 2),
                "win_rate": round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1),
            })
    return out


def compute_critic_scorecard(horizon: int = DEFAULT_HORIZON) -> list[dict]:
    """
    Hit-rate del critico adversarial medido contra shadow_results (solo stocks):
    retorno forward por veredicto (keep/trim/veto).
    """
    with get_session() as session:
        rows = (
            session.query(CriticVerdict.verdict, ShadowResult.return_pct)
            .join(AssetAnalysis, and_(
                AssetAnalysis.run_id == CriticVerdict.run_id,
                AssetAnalysis.ticker == CriticVerdict.ticker,
            ))
            .join(ShadowResult, and_(
                ShadowResult.analysis_id == AssetAnalysis.id,
                ShadowResult.horizon_days == horizon,
            ))
            .filter(AssetAnalysis.asset_type == "stock")
            .all()
        )
    return _aggregate_verdicts(rows)


def compute_selection_value(
    horizon: int = DEFAULT_HORIZON,
    top_k: int = 3,
    min_rows: int = 12,
) -> Optional[dict]:
    """
    ¿Anaden valor la sintesis y el critico sobre el composite puro?
    Con retornos SHADOW homogeneos (solo stocks, buy&hold sin stops) compara:
      mean_all            media de TODOS los analizados
      mean_top_composite  media del top-k por composite de cada run
      mean_picks          media de los que acabaron siendo top picks
    Devuelve None con menos de `min_rows` filas shadow.
    """
    with get_session() as session:
        rows = (
            session.query(
                AssetAnalysis.run_id, AssetAnalysis.ticker,
                AssetAnalysis.composite_score, ShadowResult.return_pct,
            )
            .join(ShadowResult, ShadowResult.analysis_id == AssetAnalysis.id)
            .filter(ShadowResult.horizon_days == horizon)
            .filter(AssetAnalysis.asset_type == "stock")
            .all()
        )
        picked = {
            (p.run_id, (p.ticker or "").upper())
            for p in session.query(TopPick.run_id, TopPick.ticker)
            .filter(TopPick.asset_type == "stock")
            .all()
        }

    rows = [r for r in rows if r[3] is not None]
    if len(rows) < min_rows:
        return None

    all_rets = [r[3] for r in rows]
    pick_rets = [r[3] for r in rows if (r[0], (r[1] or "").upper()) in picked]

    by_run: dict = {}
    for run_id, _ticker, comp, ret in rows:
        by_run.setdefault(run_id, []).append((comp if comp is not None else -1.0, ret))
    top_rets: list = []
    for items in by_run.values():
        items.sort(key=lambda x: x[0], reverse=True)
        top_rets.extend(r for _, r in items[:top_k])

    def _mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    return {
        "horizon_days": horizon,
        "n_all": len(all_rets),
        "mean_all": _mean(all_rets),
        "n_top_composite": len(top_rets),
        "mean_top_composite": _mean(top_rets),
        "n_picks": len(pick_rets),
        "mean_picks": _mean(pick_rets),
    }


# ============================================================
# Auto-reweight
# ============================================================
def compute_suggested_weights(
    horizon: int = DEFAULT_HORIZON,
    asset_type: str = "stock",
) -> Optional[dict]:
    """
    Calcula pesos sugeridos para el composite_score basandose en la correlacion
    de cada agente con el retorno real.

    Algoritmo (CORREGIDO):
      1. Toma `max(0, correlation)` como "fuerza predictiva" de cada agente.
         Una correlacion NEGATIVA significa que el agente predice MAL (sus
         scores altos -> peores retornos). Tomar `abs()` como hacia la version
         original recompensaba a los agentes que predicen mal: error grave.
      2. Aplica un suelo (WEIGHT_FLOOR) para no matar ningun agente
         por una mala racha que probablemente sea ruido.
      3. Si la correlacion es NEGATIVA y MAGNITUD > 0.15 (no ruido), emite
         un warning -- ese agente puede estar contraproducente.
      4. Normaliza a sum=1.0.

    Devuelve None si no hay suficientes datos.
    """
    contributions = compute_agent_contributions(horizon, asset_type=asset_type)
    if not contributions:
        return None
    # Bug #2: gatear con el MAXIMO n entre agentes (antes solo miraba el del
    # tecnico via contributions[0].n). Si ni el agente mejor cubierto alcanza el
    # minimo, no aprendemos pesos todavia.
    max_n = max(c.n for c in contributions)
    if max_n < MIN_SAMPLE_REWEIGHT:
        logger.info(
            "Insufficient data for auto-reweight (max n=%d, need>=%d)",
            max_n, MIN_SAMPLE_REWEIGHT,
        )
        return None

    # F2: el fundamental crypto ahora lleva senal real (tokenomics deterministico:
    # TVL momentum + valoracion + dilucion), no la antigua constante 5. Por eso
    # entra al reweight como en equities, sin trato especial.
    valid_agents = ["technical", "fundamental", "sentiment"]

    raw_weights: dict[str, float] = {}
    correlations: dict[str, float] = {}
    for c in contributions:
        if c.agent not in valid_agents:
            continue
        if c.correlation is None or c.n < MIN_SAMPLE_REWEIGHT:
            # Bug #2: cada agente gatea con SU PROPIO n. Una correlacion calculada
            # con < MIN_SAMPLE muestras (los LLM caen a None en _error y reducen su
            # n efectivo) es ruido y no debe mover el peso: ese agente entra al
            # floor ("no opina") en vez de dominar o hundir el composite.
            strength = WEIGHT_FLOOR
        elif c.correlation < -0.15:
            # Senal de que el agente esta confundiendose. NO le damos peso
            # mas alla del floor -- equivalente a "no opina".
            logger.warning(
                "Agent %s [%s] has NEGATIVE corr=%.3f at horizon %dd. "
                "Floored to %.2f. Consider revising the prompt.",
                c.agent, asset_type, c.correlation, horizon, WEIGHT_FLOOR,
            )
            strength = WEIGHT_FLOOR
        else:
            # Solo cuenta la parte positiva de la correlacion.
            strength = max(c.correlation, 0.0)
            strength = max(strength, WEIGHT_FLOOR)
        raw_weights[c.agent] = strength
        correlations[c.agent] = c.correlation if c.correlation is not None else 0.0

    total = sum(raw_weights.values())
    if total == 0:
        return None
    normalized = {k: round(v / total, 3) for k, v in raw_weights.items()}

    return {
        "weights": normalized,
        "correlations": correlations,
        "sample_size": max_n,
        "horizon_days": horizon,
        "asset_type": asset_type,
    }


def auto_reweight(horizon: int = DEFAULT_HORIZON) -> dict:
    """
    Calcula y persiste pesos nuevos para stocks si hay datos suficientes.
    Devuelve un dict con lo aplicado.
    """
    applied: dict = {}
    for asset_type in ("stock",):
        suggested = compute_suggested_weights(horizon, asset_type)
        if suggested is None:
            continue
        w = suggested["weights"]
        save_weights(
            asset_type=asset_type,
            horizon_days=horizon,
            technical=w.get("technical", WEIGHT_FLOOR),
            fundamental=w.get("fundamental", WEIGHT_FLOOR),
            sentiment=w.get("sentiment", WEIGHT_FLOOR),
            sample_size=suggested["sample_size"],
            correlations=suggested["correlations"],
            method="correlation",
            notes=f"auto-reweight at horizon {horizon}d",
        )
        applied[asset_type] = suggested
        logger.info(
            "Auto-reweight %s: %s (n=%d)",
            asset_type, w, suggested["sample_size"],
        )
    return applied


# ============================================================
# Reporte completo
# ============================================================
def build_report(asset_type: Optional[str] = "stock") -> PerformanceReport:
    """Construye el reporte completo de performance (solo stocks por defecto)."""
    effective_type = asset_type or "stock"
    with get_session() as session:
        total = session.query(TopPick).filter_by(asset_type=effective_type).count()
        backtested = (
            session.query(TopPick)
            .filter_by(asset_type=effective_type, backtested=True)
            .count()
        )

    horizons = compute_horizon_stats(effective_type)
    contributions = compute_agent_contributions(DEFAULT_HORIZON, effective_type)
    calibration = compute_calibration(DEFAULT_HORIZON, asset_type=effective_type)
    best, worst = top_bottom_picks(DEFAULT_HORIZON, asset_type=effective_type)
    suggested = compute_suggested_weights(DEFAULT_HORIZON, effective_type) or {}

    return PerformanceReport(
        total_picks=total,
        backtested_picks=backtested,
        by_horizon=horizons,
        agent_contributions=contributions,
        calibration=calibration,
        best_picks=best,
        worst_picks=worst,
        suggested_weights=suggested,
    )


# ============================================================
# R8 + R9: Protocolo anti-ilusion de alpha y memoria episodica
# ============================================================
def _brier_from_pairs(pairs: list[tuple[float, bool]]) -> Optional[float]:
    """Brier score puro: mean((p - y)^2). Menor es mejor (0=perfecto, 0.25=azar 50/50)."""
    if len(pairs) < 5:
        return None
    err = sum((float(p) - (1.0 if y else 0.0)) ** 2 for p, y in pairs)
    return round(err / len(pairs), 4)


def compute_brier_score(horizon: int = DEFAULT_HORIZON) -> Optional[dict]:
    """R9: mide si `confidence` del sistema es una probabilidad calibrada real."""
    with get_session() as session:
        rows = (
            session.query(TopPick.confidence, BacktestResult.return_pct)
            .join(BacktestResult, BacktestResult.pick_id == TopPick.id)
            .filter(TopPick.asset_type == "stock")
            .filter(BacktestResult.horizon_days == horizon)
            .all()
        )
    pairs = [
        (max(0.0, min(1.0, float(conf))), float(ret) > 0)
        for conf, ret in rows
        if conf is not None and ret is not None
    ]
    brier = _brier_from_pairs(pairs)
    if brier is None:
        return None
    mean_conf = round(sum(p for p, _ in pairs) / len(pairs), 3)
    emp_win = round(sum(1 for _, y in pairs if y) / len(pairs), 3)
    return {
        "n": len(pairs),
        "brier_score": brier,
        "mean_confidence": mean_conf,
        "empirical_win_rate": emp_win,
        "overconfidence_gap": round(mean_conf - emp_win, 3),
    }


def compute_regime_breakdown(horizon: int = DEFAULT_HORIZON) -> list[dict]:
    """R9: desglosa win-rate, retorno medio y alpha por regimen macro del run."""
    with get_session() as session:
        rows = (
            session.query(
                AgentRun.macro_regime,
                BacktestResult.return_pct,
                BacktestResult.alpha_pct,
            )
            .join(TopPick, TopPick.run_id == AgentRun.run_id)
            .join(BacktestResult, BacktestResult.pick_id == TopPick.id)
            .filter(TopPick.asset_type == "stock")
            .filter(BacktestResult.horizon_days == horizon)
            .all()
        )
    grouped: dict[str, list[tuple[float, Optional[float]]]] = {}
    for reg, ret, alpha in rows:
        if ret is None:
            continue
        key = str(reg or "unknown")
        grouped.setdefault(key, []).append((float(ret), float(alpha) if alpha is not None else None))

    out: list[dict] = []
    for reg, items in sorted(grouped.items()):
        rets = [r for r, _ in items]
        alphas = [a for _, a in items if a is not None]
        out.append({
            "regime": reg,
            "n": len(rets),
            "win_rate": round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1),
            "mean_return": round(sum(rets) / len(rets), 2),
            "mean_alpha": round(sum(alphas) / len(alphas), 2) if alphas else None,
        })
    return out


def compute_llm_cost_summary() -> dict:
    """R9: resumen acumulado de coste de inferencia LLM sobre todos los runs."""
    with get_session() as session:
        rows = (
            session.query(
                AgentRun.llm_calls,
                AgentRun.input_tokens,
                AgentRun.output_tokens,
                AgentRun.estimated_cost_usd,
            )
            .filter(AgentRun.estimated_cost_usd.isnot(None))
            .all()
        )
    if not rows:
        return {"runs": 0, "total_cost_usd": 0.0, "avg_cost_usd": 0.0, "total_calls": 0}
    total_cost = sum(float(r[3] or 0.0) for r in rows)
    total_calls = sum(int(r[0] or 0) for r in rows)
    return {
        "runs": len(rows),
        "total_cost_usd": round(total_cost, 4),
        "avg_cost_usd": round(total_cost / len(rows), 4),
        "total_calls": total_calls,
    }


def build_calibration_brief(
    horizon: int = DEFAULT_HORIZON,
    min_samples: int = 25,
) -> Optional[str]:
    """
    R8: memoria episodica estadistica (estilo FinMem/Reflexion SIN sobreajuste
    narrativo). Cuando hay >= min_samples picks evaluados a `horizon` dias,
    construye un bloque compacto (3-5 lineas) con calibracion real, rendimiento
    por regimen y hit-rate del critico para inyectar en Synthesis/Critic.
    """
    brier = compute_brier_score(horizon)
    if not brier or brier["n"] < min_samples:
        return None

    lines = [
        f"Memoria estadistica real ({brier['n']} picks evaluados a {horizon}d):",
        (
            f"- Calibracion: confianza media={brier['mean_confidence']:.0%} vs "
            f"win-rate real={brier['empirical_win_rate']:.0%} "
            f"(Brier={brier['brier_score']:.3f}, gap={brier['overconfidence_gap']:+.0%})."
        ),
    ]
    if brier["overconfidence_gap"] > 0.12:
        lines.append(
            "- ALERTA OVERCONFIDENCE: tus confidences previas han sido sistematicamente "
            "optimistas; reduce confidence ~10-15pp en ideas dudosas."
        )

    regimes = compute_regime_breakdown(horizon)
    if regimes:
        reg_str = ", ".join(
            f"{r['regime']}: {r['win_rate']}% win / {r['mean_return']:+.1f}% (n={r['n']})"
            for r in regimes if r["n"] >= 5
        )
        if reg_str:
            lines.append(f"- Rendimiento por regimen: {reg_str}.")

    scorecard = compute_critic_scorecard(horizon)
    if scorecard:
        sc_str = ", ".join(
            f"{s['verdict']}={s['mean_return']:+.1f}% (n={s['n']})" for s in scorecard
        )
        lines.append(f"- Scorecard del critico: {sc_str}.")

    return "\n".join(lines)

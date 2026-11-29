"""
Capa de persistencia (SQLite via SQLAlchemy).

Tablas:
  - agent_runs       Una fila por ejecucion del pipeline.
  - asset_analyses   Una fila por (run, ticker).
  - top_picks        Top-N picks de cada run con precio de entrada (para backtest).
  - backtest_results Rendimiento real evaluado N dias despues.
  - alerts           Alertas generadas (confidence alta o eventos relevantes).
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator, Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

logger = logging.getLogger(__name__)

DB_PATH = os.getenv("SQLITE_DB_PATH", "storage/agents.db")

# `check_same_thread=False` permite usar la sesion en hilos de LangGraph (ejecuta
# en paralelo). `timeout=30` hace que un escritor espere hasta 30s si la BD esta
# bloqueada en vez de lanzar "database is locked" de inmediato (hasta 8 hilos
# escriben save_analysis/save_alert a la vez durante el fan-out).
engine = create_engine(
    f"sqlite:///{DB_PATH}",
    echo=False,
    connect_args={"check_same_thread": False, "timeout": 30},
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_conn, _connection_record):
    """WAL permite lectores y un escritor concurrentes (mejor que el rollback
    journal por defecto, que serializa todo). busy_timeout cubre el caso de
    multiples escritores en paralelo. synchronous=NORMAL es seguro con WAL."""
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA synchronous=NORMAL")
    finally:
        cursor.close()


Base = declarative_base()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id          = Column(Integer, primary_key=True)
    run_id      = Column(String(36), unique=True, index=True)
    started_at  = Column(DateTime, default=datetime.utcnow)
    finished_at = Column(DateTime, nullable=True)
    status      = Column(String(20))  # running | completed | failed
    duration_s  = Column(Float, nullable=True)
    report_path = Column(String(255), nullable=True)
    error       = Column(Text, nullable=True)

    n_stocks    = Column(Integer, default=0)
    # Columna historica conservada para compatibilidad con BDs SQLite existentes.
    n_crypto    = Column(Integer, default=0)
    n_news      = Column(Integer, default=0)

    # Telemetria de uso y coste LLM por run (auditoria de costes)
    llm_calls           = Column(Integer, default=0)
    input_tokens        = Column(Integer, default=0)
    cached_tokens       = Column(Integer, default=0)
    output_tokens       = Column(Integer, default=0)
    reasoning_tokens    = Column(Integer, default=0)
    estimated_cost_usd  = Column(Float, nullable=True)
    cost_breakdown_json = Column(Text, nullable=True)
    macro_regime        = Column(String(30), nullable=True)


class AssetAnalysis(Base):
    __tablename__ = "asset_analyses"

    id          = Column(Integer, primary_key=True)
    run_id      = Column(String(36), index=True)
    analyzed_at = Column(DateTime, default=datetime.utcnow)
    ticker      = Column(String(20), index=True)
    asset_type  = Column(String(20))   # stock | crypto

    technical_score    = Column(Float, nullable=True)
    fundamental_score  = Column(Float, nullable=True)
    sentiment_score    = Column(Float, nullable=True)
    composite_score    = Column(Float, nullable=True)

    recommendation = Column(String(20))
    confidence     = Column(Float)

    technical_data   = Column(Text, nullable=True)
    fundamental_data = Column(Text, nullable=True)
    sentiment_data   = Column(Text, nullable=True)
    synthesis_notes  = Column(Text, nullable=True)

    price_at_analysis = Column(Float, nullable=True)

    __table_args__ = (
        Index("ix_run_ticker", "run_id", "ticker"),
        Index("ix_ticker_date", "ticker", "analyzed_at"),
    )


class TopPick(Base):
    __tablename__ = "top_picks"

    id           = Column(Integer, primary_key=True)
    run_id       = Column(String(36), index=True)
    picked_at    = Column(DateTime, default=datetime.utcnow)
    ticker       = Column(String(20), index=True)
    asset_type   = Column(String(20))
    rank         = Column(Integer)
    composite_score = Column(Float)
    confidence   = Column(Float)
    entry_price  = Column(Float)
    target_price = Column(Float, nullable=True)
    stop_loss    = Column(Float, nullable=True)
    time_horizon = Column(String(20), nullable=True)
    reasoning    = Column(Text)
    backtested   = Column(Boolean, default=False)


class BacktestResult(Base):
    __tablename__ = "backtest_results"

    id              = Column(Integer, primary_key=True)
    pick_id         = Column(Integer, index=True)
    ticker          = Column(String(20), index=True)
    evaluated_at    = Column(DateTime, default=datetime.utcnow)
    horizon_days    = Column(Integer, index=True)   # 7, 14, 30, 60, 90
    days_elapsed    = Column(Integer)                # dias reales desde picked_at
    entry_price     = Column(Float)                  # precio en el momento del pick (cierre previo)
    exec_entry_price = Column(Float, nullable=True)  # entrada EJECUTABLE: Open de la 1a sesion tras el pick
    exit_price      = Column(Float)
    return_pct      = Column(Float)              # return REALIZADO (honra stop/target intra-periodo)
    raw_return_pct  = Column(Float, nullable=True)  # return buy&hold al cierre del horizonte (sin stop)
    benchmark_pct   = Column(Float, nullable=True)
    alpha_pct       = Column(Float, nullable=True)
    hit_target      = Column(Boolean, default=False)
    hit_stop_loss   = Column(Boolean, default=False)

    __table_args__ = (
        Index("ix_pick_horizon", "pick_id", "horizon_days"),
    )


class AgentWeights(Base):
    """
    Pesos del composite score aprendidos a partir del rendimiento historico.
    Cada vez que se reajustan, se inserta una fila nueva (no se actualiza la anterior).
    Esto permite ver la evolucion de los pesos a lo largo del tiempo.
    """
    __tablename__ = "agent_weights"

    id                 = Column(Integer, primary_key=True)
    computed_at        = Column(DateTime, default=datetime.utcnow, index=True)
    asset_type         = Column(String(20), index=True)   # stock | crypto
    horizon_days       = Column(Integer)                  # horizonte usado para aprender
    technical_weight   = Column(Float)
    fundamental_weight = Column(Float)
    sentiment_weight   = Column(Float)
    sample_size        = Column(Integer)                  # n.o de picks usados
    technical_corr     = Column(Float, nullable=True)     # correlacion score vs return
    fundamental_corr   = Column(Float, nullable=True)
    sentiment_corr     = Column(Float, nullable=True)
    method             = Column(String(30))               # 'correlation' | 'manual'
    active             = Column(Boolean, default=True)    # solo la mas reciente esta activa
    notes              = Column(Text, nullable=True)


class ShadowResult(Base):
    """
    Shadow-tracking (Fase 1, produccion 2026-07): retorno forward buy&hold de
    TODOS los activos analizados, no solo de los top picks. Descensura el
    aprendizaje de pesos (la correlacion score~retorno se media solo sobre los
    elegidos: muestra sesgada por el propio selector) y permite medir si la
    sintesis y el critico anaden valor sobre el composite puro.
    Sin stops/targets: mide la SENAL, no la estrategia.
    """
    __tablename__ = "shadow_results"

    id               = Column(Integer, primary_key=True)
    analysis_id      = Column(Integer, index=True)      # FK logica a asset_analyses.id
    run_id           = Column(String(36), index=True)
    ticker           = Column(String(20), index=True)
    asset_type       = Column(String(20))
    horizon_days     = Column(Integer, index=True)
    entry_price      = Column(Float)                    # precio en el analisis (cierre previo)
    exec_entry_price = Column(Float, nullable=True)     # Open de la 1a sesion tras el analisis
    exit_price       = Column(Float)
    return_pct       = Column(Float)                    # buy&hold neto de friccion
    benchmark_pct    = Column(Float, nullable=True)     # IWM (stocks) / BTC (crypto)
    alpha_pct        = Column(Float, nullable=True)
    evaluated_at     = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_shadow_analysis_h", "analysis_id", "horizon_days"),
    )


class CriticVerdict(Base):
    """
    Veredictos del critico adversarial por run/ticker (Fase 1). Permite medir
    su hit-rate contra shadow_results: si los 'veto' no rinden peor que los
    'keep', el critico no esta anadiendo valor.
    """
    __tablename__ = "critic_verdicts"

    id         = Column(Integer, primary_key=True)
    run_id     = Column(String(36), index=True)
    ticker     = Column(String(20), index=True)
    verdict    = Column(String(10))       # keep | trim | veto
    reason     = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Alert(Base):
    __tablename__ = "alerts"

    id         = Column(Integer, primary_key=True)
    run_id     = Column(String(36), index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    ticker     = Column(String(20))
    severity   = Column(String(10))  # info | warning | critical
    title      = Column(String(255))
    message    = Column(Text)
    acknowledged = Column(Boolean, default=False)


class DailyBar(Base):
    """
    Cache local de velas diarias (produccion 2026-07). Poblado por el colector
    Polygon (grouped daily: 1 llamada = TODO el mercado US de un dia), lo que
    elimina el cuello de botella de yfinance en el screening. El screener lee de
    aqui (0 llamadas en vivo) y puede cubrir todo el universo, no ~200 tickers.
    'date' es YYYY-MM-DD (str) para dedup trivial y comparacion lexicografica.
    """
    __tablename__ = "daily_bars"

    id     = Column(Integer, primary_key=True)
    ticker = Column(String(20), index=True)
    date   = Column(String(10), index=True)   # YYYY-MM-DD
    open   = Column(Float)
    high   = Column(Float)
    low    = Column(Float)
    close  = Column(Float)
    volume = Column(Float)

    __table_args__ = (
        Index("ix_bar_ticker_date", "ticker", "date", unique=True),
    )


# ============================================================
# Helpers
# ============================================================

def _existing_columns(table: str) -> set[str]:
    """Devuelve el conjunto de columnas existentes en `table` (SQLite)."""
    from sqlalchemy import text
    with engine.connect() as conn:
        result = conn.execute(text(f"PRAGMA table_info({table})"))
        return {row[1] for row in result.fetchall()}


def _migrate_sqlite() -> None:
    """
    Migracion idempotente para BDs existentes que se crearon antes de
    incorporar horizon_days a backtest_results.
    SQLite soporta ALTER TABLE ADD COLUMN sin pegas.
    """
    from sqlalchemy import text

    if "backtest_results" not in Base.metadata.tables:
        return

    cols = _existing_columns("backtest_results")
    if cols and "horizon_days" not in cols:
        with engine.begin() as conn:
            conn.execute(text(
                "ALTER TABLE backtest_results "
                "ADD COLUMN horizon_days INTEGER DEFAULT 30"
            ))
        logger.info("Migrated backtest_results: added horizon_days column")

    if cols and "raw_return_pct" not in cols:
        with engine.begin() as conn:
            conn.execute(text(
                "ALTER TABLE backtest_results ADD COLUMN raw_return_pct FLOAT"
            ))
        logger.info("Migrated backtest_results: added raw_return_pct column")

    if cols and "exec_entry_price" not in cols:
        with engine.begin() as conn:
            conn.execute(text(
                "ALTER TABLE backtest_results ADD COLUMN exec_entry_price FLOAT"
            ))
        logger.info("Migrated backtest_results: added exec_entry_price column")

    # Migracion idempotente para telemetria de costes LLM en agent_runs.
    run_cols = _existing_columns("agent_runs")
    if run_cols:
        additions = [
            ("llm_calls", "INTEGER DEFAULT 0"),
            ("input_tokens", "INTEGER DEFAULT 0"),
            ("cached_tokens", "INTEGER DEFAULT 0"),
            ("output_tokens", "INTEGER DEFAULT 0"),
            ("reasoning_tokens", "INTEGER DEFAULT 0"),
            ("estimated_cost_usd", "FLOAT"),
            ("cost_breakdown_json", "TEXT"),
            ("macro_regime", "VARCHAR(30)"),
        ]
        for col_name, col_type in additions:
            if col_name not in run_cols:
                with engine.begin() as conn:
                    conn.execute(text(
                        f"ALTER TABLE agent_runs ADD COLUMN {col_name} {col_type}"
                    ))
                logger.info("Migrated agent_runs: added %s column", col_name)


def init_db() -> None:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    Base.metadata.create_all(engine)
    _migrate_sqlite()
    logger.info("Database initialized at %s", DB_PATH)


def checkpoint_db() -> None:
    """
    Fuerza un `PRAGMA wal_checkpoint(TRUNCATE)` para consolidar los ficheros
    -wal/-shm dentro del unico fichero `storage/agents.db`. Esencial antes de
    persistir la BD entre ejecuciones efimeras en GitHub Actions.
    """
    from sqlalchemy import text
    try:
        with engine.connect() as conn:
            conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
    except Exception as exc:
        logger.debug("SQLite WAL checkpoint skipped: %s", exc)


# ============================================================
# Helpers de pesos aprendidos
# ============================================================

# Fallback hardcoded SOLO para cuando get_active_weights se llama sin contexto
# YAML y aun no hay pesos aprendidos. Debe reflejar la filosofia scout actual
# (config/watchlist.yaml: stock 50/20/30) y no los pesos blue-chip pre-pivot.
DEFAULT_WEIGHTS = {
    "stock": {"technical": 0.50, "fundamental": 0.20, "sentiment": 0.30},
}


def get_active_weights(asset_type: str) -> dict:
    """
    Devuelve los pesos aprendidos mas recientes para `asset_type`.
    Si no hay ninguno, devuelve los pesos por defecto.
    """
    with get_session() as session:
        row = (
            session.query(AgentWeights)
            .filter_by(asset_type=asset_type, active=True)
            .order_by(AgentWeights.computed_at.desc())
            .first()
        )
        if row:
            return {
                "technical": row.technical_weight,
                "fundamental": row.fundamental_weight,
                "sentiment": row.sentiment_weight,
                "_source": f"learned@{row.computed_at:%Y-%m-%d} (n={row.sample_size})",
            }
    # Etiqueta "default_hardcoded" (no "default_yaml"): estos son los defaults
    # del codigo, NO los del YAML. _resolve_weights distingue por el prefijo
    # "learned"; cualquier otro valor hace que el supervisor use el YAML.
    fallback = dict(DEFAULT_WEIGHTS.get(asset_type, DEFAULT_WEIGHTS["stock"]))
    fallback["_source"] = "default_hardcoded"
    return fallback


def save_weights(
    asset_type: str,
    horizon_days: int,
    technical: float,
    fundamental: float,
    sentiment: float,
    sample_size: int,
    correlations: dict,
    method: str = "correlation",
    notes: str = "",
) -> None:
    """Persiste un nuevo set de pesos y desactiva los anteriores del mismo asset_type."""
    with get_session() as session:
        session.query(AgentWeights).filter_by(asset_type=asset_type, active=True).update(
            {"active": False}
        )
        session.add(
            AgentWeights(
                asset_type=asset_type,
                horizon_days=horizon_days,
                technical_weight=technical,
                fundamental_weight=fundamental,
                sentiment_weight=sentiment,
                sample_size=sample_size,
                technical_corr=correlations.get("technical"),
                fundamental_corr=correlations.get("fundamental"),
                sentiment_corr=correlations.get("sentiment"),
                method=method,
                active=True,
                notes=notes,
            )
        )


@contextmanager
def get_session() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def save_analysis(
    run_id: str,
    ticker: str,
    asset_type: str,
    analysis: dict,
    price: Optional[float] = None,
) -> None:
    with get_session() as session:
        session.add(
            AssetAnalysis(
                run_id=run_id,
                ticker=ticker,
                asset_type=asset_type,
                technical_score=analysis.get("technical_score"),
                fundamental_score=analysis.get("fundamental_score"),
                sentiment_score=analysis.get("sentiment_score"),
                composite_score=analysis.get("composite_score"),
                recommendation=analysis.get("recommendation"),
                confidence=analysis.get("confidence", 0),
                technical_data=json.dumps(analysis.get("technical_data", {}), default=str),
                fundamental_data=json.dumps(analysis.get("fundamental_data", {}), default=str),
                sentiment_data=json.dumps(analysis.get("sentiment_data", {}), default=str),
                synthesis_notes=analysis.get("synthesis_notes", ""),
                price_at_analysis=price,
            )
        )


def save_alert(run_id: str, ticker: str, severity: str, title: str, message: str) -> None:
    with get_session() as session:
        session.add(
            Alert(
                run_id=run_id,
                ticker=ticker,
                severity=severity,
                title=title,
                message=message,
            )
        )


def get_recent_top_picks(days: int, exclude_run_id: Optional[str] = None) -> dict:
    """
    Pick MAS RECIENTE por ticker en los ultimos `days` dias, excluyendo
    `exclude_run_id` (tipicamente el run actual, cuyos picks ya estan
    persistidos cuando se genera el informe). Alimenta el seguimiento de
    ideas entre runs (analysis/followup.py).

    Devuelve {TICKER_UPPER: {ticker, picked_at, composite_score, rank}}.
    """
    from datetime import timedelta

    cutoff = datetime.utcnow() - timedelta(days=days)
    out: dict = {}
    with get_session() as session:
        q = (
            session.query(TopPick)
            .filter(TopPick.picked_at >= cutoff)
            .order_by(TopPick.picked_at.desc())
        )
        if exclude_run_id:
            q = q.filter(TopPick.run_id != exclude_run_id)
        for p in q.all():
            key = (p.ticker or "").upper()
            if key and key not in out:   # orden desc -> el primero es el mas reciente
                out[key] = {
                    "ticker": p.ticker,
                    "picked_at": p.picked_at.strftime("%Y-%m-%d"),
                    "composite_score": p.composite_score,
                    "rank": p.rank,
                }
    return out


def get_historical_scores(ticker: str, limit: int = 30) -> list[dict]:
    with get_session() as session:
        rows = (
            session.query(AssetAnalysis)
            .filter_by(ticker=ticker)
            .order_by(AssetAnalysis.analyzed_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "date": r.analyzed_at.strftime("%Y-%m-%d"),
                "composite": r.composite_score,
                "recommendation": r.recommendation,
                "price": r.price_at_analysis,
            }
            for r in rows
        ]


# ============================================================
# Cache local de velas diarias (Polygon)
# ============================================================
def stored_bar_dates() -> set:
    """Fechas (YYYY-MM-DD) ya presentes en daily_bars. Para dedup del update."""
    with get_session() as session:
        return {d[0] for d in session.query(DailyBar.date).distinct().all()}


def upsert_daily_bars(rows: list[dict]) -> int:
    """
    Inserta velas (dicts con ticker/date/open/high/low/close/volume) ignorando
    las que ya existan (unique ticker+date). Devuelve cuantas se insertaron.
    """
    if not rows:
        return 0
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    stmt = sqlite_insert(DailyBar.__table__).prefix_with("OR IGNORE")
    with get_session() as session:
        result = session.execute(stmt, rows)
        return result.rowcount or 0


def get_bars(ticker: str, limit_days: int = 400) -> list[tuple]:
    """
    Ultimas `limit_days` velas de `ticker` del store, ordenadas ASC por fecha.
    Devuelve [(date, open, high, low, close, volume), ...]. El colector las
    convierte a DataFrame para reutilizar la logica del screener.
    """
    with get_session() as session:
        rows = (
            session.query(
                DailyBar.date, DailyBar.open, DailyBar.high,
                DailyBar.low, DailyBar.close, DailyBar.volume,
            )
            .filter(DailyBar.ticker == ticker.upper())
            .order_by(DailyBar.date.desc())
            .limit(limit_days)
            .all()
        )
    return list(reversed(rows))

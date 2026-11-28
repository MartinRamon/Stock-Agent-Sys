"""
Backtester multi-horizonte (solo stocks).

Para cada TopPick (asset_type='stock') evaluamos el rendimiento a 7, 14, 30, 60
y 90 dias desde su fecha de seleccion. Las filas historicas de otros tipos en
SQLite existente se ignoran limpiamente para mantener compatibilidad con BDs previas.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import requests
import yaml
import yfinance as yf

from storage.db import (
    AssetAnalysis,
    BacktestResult,
    ShadowResult,
    TopPick,
    checkpoint_db,
    get_session,
)

logger = logging.getLogger(__name__)

HORIZONS = [7, 14, 30, 60, 90]


# ============================================================
# Precios historicos
# ============================================================
def _naive_index(hist: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Indice datetime naive (sin tz) para comparar por fecha."""
    if hist is None or hist.empty:
        return None
    if getattr(hist.index, "tz", None) is not None:
        hist = hist.copy()
        hist.index = hist.index.tz_localize(None)
    return hist


def _fetch_history(ticker: str, start: datetime, end: datetime) -> Optional[pd.DataFrame]:
    """OHLCV diario de [start-5d, end+5d] en UNA descarga."""
    try:
        hist = yf.Ticker(ticker).history(
            start=(start - timedelta(days=5)).strftime("%Y-%m-%d"),
            end=(end + timedelta(days=5)).strftime("%Y-%m-%d"),
            auto_adjust=True,
        )
        return _naive_index(hist)
    except Exception as exc:
        logger.warning("history %s failed: %s", ticker, exc)
        return None


def _first_open_on_or_after(hist: Optional[pd.DataFrame], when: datetime) -> Optional[float]:
    """Open de la PRIMERA sesion con fecha >= when (entrada ejecutable)."""
    if hist is None or hist.empty:
        return None
    try:
        mask = hist.index >= pd.Timestamp(when.date() if hasattr(when, "date") else when)
        if not mask.any():
            return None
        o = hist.loc[mask].iloc[0].get("Open")
        return float(o) if pd.notna(o) and o > 0 else None
    except Exception:
        return None


def _close_nearest(
    hist: Optional[pd.DataFrame],
    when: datetime,
    tolerance_days: int = 3,
) -> Optional[float]:
    """Close de la vela mas cercana a `when` (±tolerance_days por festivos)."""
    if hist is None or hist.empty:
        return None
    try:
        target = pd.Timestamp(when.date() if hasattr(when, "date") else when)
        deltas = (hist.index - target).to_series().abs()
        i = deltas.argmin()
        if deltas.iloc[i] > pd.Timedelta(days=tolerance_days):
            return None
        c = hist.iloc[i].get("Close")
        return float(c) if pd.notna(c) and c > 0 else None
    except Exception:
        return None


def _path_extremes(
    hist: Optional[pd.DataFrame],
    start: datetime,
    end: datetime,
) -> tuple[Optional[float], Optional[float]]:
    """(High maximo, Low minimo) en [start.date(), end.date()] o (None, None)."""
    if hist is None or hist.empty:
        return None, None
    try:
        lo = pd.Timestamp(start.date())
        hi = pd.Timestamp(end.date())
        window = hist.loc[(hist.index >= lo) & (hist.index <= hi)]
        if window.empty:
            return None, None
        return float(window["High"].max()), float(window["Low"].min())
    except Exception:
        return None, None


def _hit_flags_from_extremes(
    path_high: Optional[float],
    path_low: Optional[float],
    target_level: Optional[float],
    stop_level: Optional[float],
) -> tuple[Optional[bool], Optional[bool]]:
    """(hit_target, hit_stop) mirando los extremos del path."""
    if path_high is None or path_low is None:
        return None, None
    hit_t = target_level is not None and path_high >= target_level
    hit_s = stop_level is not None and path_low <= stop_level
    return hit_t, hit_s


def _benchmark_window_return(
    bench_hist: Optional[pd.DataFrame],
    start: datetime,
    end: datetime,
) -> Optional[float]:
    """Return % del benchmark con entrada ejecutable (Open) y salida en Close."""
    entry = _first_open_on_or_after(bench_hist, start)
    exit_p = _close_nearest(bench_hist, end)
    if not entry or not exit_p:
        return None
    return round((exit_p / entry - 1) * 100, 2)


# ============================================================
# Realismo: costes de transaccion + delisting (Block D)
# ============================================================
def _round_trip_cost_pct(asset_type: str, bt_cfg: dict) -> float:
    """Coste total ida+vuelta en % (comision + slippage) para stocks."""
    commission = float(bt_cfg.get("commission_bps_per_side", 5))
    slippage = float(bt_cfg.get("slippage_bps_stock", 45))
    return 2 * (commission + slippage) / 100.0


def _benchmark_cost_pct(bt_cfg: dict) -> float:
    """Coste ida+vuelta del benchmark (ETF liquido: friccion minima)."""
    commission = float(bt_cfg.get("commission_bps_per_side", 5))
    slippage = float(bt_cfg.get("slippage_bps_benchmark", 2))
    return 2 * (commission + slippage) / 100.0


def _is_delisted_stock(ticker: str) -> bool:
    """True si el ticker no tiene ningun dato de precio reciente en Yahoo."""
    try:
        hist = yf.Ticker(ticker).history(period="1mo", auto_adjust=True)
        return hist is None or hist.empty
    except Exception:
        return False


_AV_QUOTE_URL = "https://www.alphavantage.co/query"


def _alpha_vantage_confirms_delisting(ticker: str) -> Optional[bool]:
    """Oraculo de desempate para confirmar delisting via Alpha Vantage GLOBAL_QUOTE."""
    key = (os.getenv("ALPHA_VANTAGE_KEY") or "").strip()
    if not key or key.upper() == "REEMPLAZAR":
        return None
    try:
        resp = requests.get(
            _AV_QUOTE_URL,
            params={"function": "GLOBAL_QUOTE", "symbol": ticker, "apikey": key},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("Alpha Vantage delisting check %s fallo: %s", ticker, exc)
        return None

    for k in ("Note", "Information", "Error Message"):
        if k in data:
            logger.warning("Alpha Vantage no concluyente para %s (%s)", ticker, k)
            return None

    quote = data.get("Global Quote")
    if not isinstance(quote, dict):
        return None
    if not quote:
        return True
    try:
        return float(quote.get("05. price")) <= 0
    except (TypeError, ValueError):
        return None


def _load_config(path: str = "config/watchlist.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _existing_horizons(session, pick_id: int) -> set[int]:
    rows = session.query(BacktestResult.horizon_days).filter_by(pick_id=pick_id).all()
    return {r[0] for r in rows if r[0] is not None}


def run_pending_backtests(config_path: str = "config/watchlist.yaml") -> int:
    """
    Evalua todos los picks de acciones pendientes a multiples horizontes.
    Las filas historicas no-stock en SQLite se ignoran sin error.
    """
    cfg = _load_config(config_path)
    bt_cfg = cfg.get("backtesting", {})
    benchmark = bt_cfg.get("benchmark", "IWM")
    delisting_loss_pct = float(bt_cfg.get("delisting_loss_pct", -100.0))
    bench_cost = _benchmark_cost_pct(bt_cfg)

    now = datetime.utcnow()
    total_evaluated = 0
    av_cache: dict[str, Optional[bool]] = {}
    hist_cache: dict[str, Optional[pd.DataFrame]] = {}
    bench_hist: Optional[pd.DataFrame] = None

    with get_session() as session:
        candidates = (
            session.query(TopPick)
            .filter(TopPick.entry_price > 0)
            .filter(TopPick.asset_type == "stock")
            .order_by(TopPick.picked_at.desc())
            .all()
        )

        maybe_pending = [p for p in candidates if (now - p.picked_at).days >= HORIZONS[0]]
        if maybe_pending:
            bench_hist = _fetch_history(
                benchmark, min(p.picked_at for p in maybe_pending), now,
            )

        for pick in candidates:
            elapsed = (now - pick.picked_at).days
            if elapsed < HORIZONS[0]:
                continue

            already = _existing_horizons(session, pick.id)
            pending = [h for h in HORIZONS if elapsed >= h and h not in already]
            if not pending:
                if len(already) >= len(HORIZONS) and not pick.backtested:
                    pick.backtested = True
                continue

            target_frac = (
                (pick.target_price / pick.entry_price - 1)
                if (pick.target_price and pick.entry_price) else None
            )
            stop_frac = (
                (pick.stop_loss / pick.entry_price - 1)
                if (pick.stop_loss and pick.entry_price) else None
            )

            if pick.ticker not in hist_cache:
                hist_cache[pick.ticker] = _fetch_history(pick.ticker, pick.picked_at, now)
            hist = hist_cache[pick.ticker]
            open_entry = _first_open_on_or_after(hist, pick.picked_at)
            eff_entry = open_entry or pick.entry_price
            entry_is_exec = bool(open_entry)

            target_level = eff_entry * (1 + target_frac) if target_frac is not None else None
            stop_level = eff_entry * (1 + stop_frac) if stop_frac is not None else None

            evaluated_in_round: set[int] = set()
            for h in pending:
                target_date = pick.picked_at + timedelta(days=h)
                exit_price = _close_nearest(hist, target_date)

                if not exit_price:
                    if _is_delisted_stock(pick.ticker):
                        if pick.ticker not in av_cache:
                            av_cache[pick.ticker] = _alpha_vantage_confirms_delisting(pick.ticker)
                        confirmed = av_cache[pick.ticker]
                        if confirmed is not True:
                            logger.warning(
                                "%s sin precio en Yahoo (posible delisting) pero "
                                "Alpha Vantage no lo confirma (%s) -> NO se graba "
                                "-100%%, se reintentara",
                                pick.ticker,
                                "sigue cotizando" if confirmed is False else "sin verificacion",
                            )
                            continue
                        if stop_frac is not None and stop_frac < 0:
                            realized_pct = round(stop_frac * 100, 2)
                            cost = _round_trip_cost_pct("stock", bt_cfg)
                            realized_net_pct = round(realized_pct - cost, 2)
                            exit_price = round(eff_entry * (1 + stop_frac), 4)
                        else:
                            realized_net_pct = delisting_loss_pct
                            exit_price = round(
                                eff_entry * (1 + delisting_loss_pct / 100), 4,
                            )
                        bench_gross = _benchmark_window_return(
                            bench_hist, pick.picked_at, target_date,
                        )
                        bench_net = (
                            round(bench_gross - bench_cost, 2)
                            if bench_gross is not None else None
                        )
                        alpha = (
                            round(realized_net_pct - bench_net, 2)
                            if bench_net is not None else None
                        )
                        session.add(BacktestResult(
                            pick_id=pick.id,
                            ticker=pick.ticker,
                            horizon_days=h,
                            days_elapsed=elapsed,
                            entry_price=pick.entry_price,
                            exec_entry_price=round(eff_entry, 4) if entry_is_exec else None,
                            exit_price=exit_price,
                            return_pct=realized_net_pct,
                            raw_return_pct=delisting_loss_pct,
                            benchmark_pct=bench_net,
                            alpha_pct=alpha,
                            hit_target=False,
                            hit_stop_loss=True,
                        ))
                        evaluated_in_round.add(h)
                        total_evaluated += 1
                        continue
                    logger.warning("No price for %s @ h=%d (transitorio)", pick.ticker, h)
                    continue

                raw_return_pct = round(((exit_price / eff_entry) - 1) * 100, 2)

                p_high, p_low = _path_extremes(hist, pick.picked_at, target_date)
                path_target, path_stop = _hit_flags_from_extremes(
                    p_high, p_low, target_level, stop_level,
                )
                path_resolved = path_target is not None and path_stop is not None

                hit_target = (
                    path_target if path_target is not None
                    else (target_level is not None and exit_price >= target_level)
                )
                hit_stop = (
                    path_stop if path_stop is not None
                    else (stop_level is not None and exit_price <= stop_level)
                )

                realized_return_pct = raw_return_pct
                if path_resolved:
                    if hit_stop and stop_frac is not None:
                        realized_return_pct = round(stop_frac * 100, 2)
                    elif hit_target and target_frac is not None:
                        realized_return_pct = round(target_frac * 100, 2)

                cost = _round_trip_cost_pct("stock", bt_cfg)
                realized_net_pct = round(realized_return_pct - cost, 2)

                bench_gross = _benchmark_window_return(
                    bench_hist, pick.picked_at, target_date,
                )
                bench_net = (
                    round(bench_gross - bench_cost, 2)
                    if bench_gross is not None else None
                )
                alpha = (
                    round(realized_net_pct - bench_net, 2)
                    if bench_net is not None else None
                )

                session.add(BacktestResult(
                    pick_id=pick.id,
                    ticker=pick.ticker,
                    horizon_days=h,
                    days_elapsed=elapsed,
                    entry_price=pick.entry_price,
                    exec_entry_price=round(eff_entry, 4) if entry_is_exec else None,
                    exit_price=exit_price,
                    return_pct=realized_net_pct,
                    raw_return_pct=raw_return_pct,
                    benchmark_pct=bench_net,
                    alpha_pct=alpha,
                    hit_target=hit_target,
                    hit_stop_loss=hit_stop,
                ))
                evaluated_in_round.add(h)
                total_evaluated += 1

            updated_horizons = already.union(evaluated_in_round)
            if len(updated_horizons) >= len(HORIZONS):
                pick.backtested = True

    n_shadow = 0
    try:
        n_shadow = run_shadow_backtests(config_path)
        if n_shadow:
            logger.info("Shadow backtests: %d (analisis, horizonte) evaluados", n_shadow)
    except Exception as exc:
        logger.warning("Shadow backtests skipped: %s", exc)

    if total_evaluated > 0:
        _dump_summary()
    if total_evaluated > 0 or n_shadow:
        try:
            from analysis.performance import auto_reweight
            auto_reweight()
        except Exception as exc:
            logger.warning("Auto-reweight skipped: %s", exc)

    checkpoint_db()
    return total_evaluated


# ============================================================
# Shadow-tracking (Fase 1): retorno forward de TODOS los stocks analizados
# ============================================================
def run_shadow_backtests(config_path: str = "config/watchlist.yaml", max_rows: int = 800) -> int:
    """
    Evalua el retorno forward buy&hold (neto de friccion, SIN stops/targets) de
    todas las acciones analizadas. Ignora filas historicas no-stock en SQLite.
    """
    cfg = _load_config(config_path)
    bt_cfg = cfg.get("backtesting", {})
    benchmark = bt_cfg.get("benchmark", "IWM")
    delisting_loss_pct = float(bt_cfg.get("delisting_loss_pct", -100.0))
    bench_cost = _benchmark_cost_pct(bt_cfg)

    now = datetime.utcnow()
    total = 0
    hist_cache: dict[str, Optional[pd.DataFrame]] = {}
    av_cache: dict[str, Optional[bool]] = {}

    with get_session() as session:
        rows = (
            session.query(AssetAnalysis)
            .filter(AssetAnalysis.price_at_analysis > 0)
            .filter(AssetAnalysis.asset_type == "stock")
            .filter(AssetAnalysis.analyzed_at <= now - timedelta(days=HORIZONS[0]))
            .order_by(AssetAnalysis.analyzed_at.desc())
            .limit(max_rows)
            .all()
        )
        if not rows:
            return 0

        done = {
            (r.analysis_id, r.horizon_days)
            for r in session.query(ShadowResult.analysis_id, ShadowResult.horizon_days).all()
        }

        oldest = min(r.analyzed_at for r in rows)
        bench_hist = _fetch_history(benchmark, oldest, now)

        for a in rows:
            elapsed = (now - a.analyzed_at).days
            pending = [h for h in HORIZONS if elapsed >= h and (a.id, h) not in done]
            if not pending:
                continue

            cost = _round_trip_cost_pct("stock", bt_cfg)

            if a.ticker not in hist_cache:
                hist_cache[a.ticker] = _fetch_history(a.ticker, a.analyzed_at, now)
            hist = hist_cache[a.ticker]
            exec_e = _first_open_on_or_after(hist, a.analyzed_at)
            eff_entry = exec_e or a.price_at_analysis

            for h in pending:
                tdate = a.analyzed_at + timedelta(days=h)
                exit_p = _close_nearest(hist, tdate)
                bg = _benchmark_window_return(bench_hist, a.analyzed_at, tdate)
                bench_ret = round(bg - bench_cost, 2) if bg is not None else None

                if not exit_p or not eff_entry:
                    if eff_entry and _is_delisted_stock(a.ticker):
                        if a.ticker not in av_cache:
                            av_cache[a.ticker] = _alpha_vantage_confirms_delisting(a.ticker)
                        if av_cache[a.ticker] is True:
                            session.add(ShadowResult(
                                analysis_id=a.id, run_id=a.run_id, ticker=a.ticker,
                                asset_type="stock", horizon_days=h,
                                entry_price=a.price_at_analysis,
                                exec_entry_price=round(exec_e, 4) if exec_e else None,
                                exit_price=round(eff_entry * (1 + delisting_loss_pct / 100), 4),
                                return_pct=delisting_loss_pct,
                                benchmark_pct=bench_ret,
                                alpha_pct=(round(delisting_loss_pct - bench_ret, 2)
                                           if bench_ret is not None else None),
                            ))
                            done.add((a.id, h))
                            total += 1
                    continue

                ret = round((exit_p / eff_entry - 1) * 100 - cost, 2)
                alpha = round(ret - bench_ret, 2) if bench_ret is not None else None
                session.add(ShadowResult(
                    analysis_id=a.id, run_id=a.run_id, ticker=a.ticker,
                    asset_type="stock", horizon_days=h,
                    entry_price=a.price_at_analysis,
                    exec_entry_price=round(exec_e, 4) if exec_e else None,
                    exit_price=round(exit_p, 4), return_pct=ret,
                    benchmark_pct=bench_ret, alpha_pct=alpha,
                ))
                done.add((a.id, h))
                total += 1

    return total


def _dump_summary() -> None:
    out_dir = os.getenv("BACKTESTS_DIR", "outputs/backtests")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"backtest_{datetime.now().strftime('%Y%m%d')}.md")

    with get_session() as session:
        results = (
            session.query(BacktestResult)
            .order_by(BacktestResult.evaluated_at.desc())
            .limit(200)
            .all()
        )

    if not results:
        return

    lines = [
        f"# Backtest Summary -- {datetime.now().strftime('%Y-%m-%d')}",
        "",
        "_Returns NETOS de comision + slippage (ida y vuelta). "
        "raw_return_pct = bruto buy&hold. Picks delisted = perdida._",
        "",
        "## Resultados por horizonte",
        "",
        "| Horizonte | N | Win rate | Ret. medio | Alpha medio |",
        "|-----------|---|----------|------------|-------------|",
    ]

    by_horizon: dict[int, list] = {}
    for r in results:
        by_horizon.setdefault(r.horizon_days or 30, []).append(r)

    for h in sorted(by_horizon):
        rows = by_horizon[h]
        wins = sum(1 for r in rows if r.return_pct > 0)
        win_rate = round(wins / len(rows) * 100, 1)
        mean_ret = round(sum(r.return_pct for r in rows) / len(rows), 2)
        alphas = [r.alpha_pct for r in rows if r.alpha_pct is not None]
        mean_alpha = round(sum(alphas) / len(alphas), 2) if alphas else "N/A"
        lines.append(f"| {h}d | {len(rows)} | {win_rate}% | {mean_ret:+.2f}% | {mean_alpha} |")

    lines += [
        "", "## Detalle reciente", "",
        "| Ticker | Horizonte | Entry | Exit | Ret % | Alpha % | Target | Stop |",
        "|--------|-----------|-------|------|-------|---------|--------|------|",
    ]
    for r in results[:50]:
        lines.append(
            f"| {r.ticker} | {r.horizon_days}d | {r.entry_price:.2f} | {r.exit_price:.2f} "
            f"| {r.return_pct:+.2f} | {r.alpha_pct if r.alpha_pct is not None else 'N/A'} "
            f"| {'YES' if r.hit_target else 'no'} | {'YES' if r.hit_stop_loss else 'no'} |"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Backtest summary -> %s", path)

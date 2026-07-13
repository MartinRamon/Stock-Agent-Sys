"""
Backtester multi-horizonte.

Para cada TopPick evaluamos el rendimiento a 7, 14, 30, 60 y 90 dias desde su
fecha de seleccion. Cada (pick, horizonte) genera una fila en BacktestResult,
asi podemos analizar la consistencia temporal del seleccionador:

  * Picks que ganan rapido vs picks de largo plazo
  * Si el seleccionador es bueno a corto pero malo a largo
  * Distribucion de retornos a lo largo del tiempo

Logica:
  1. Para cada pick, calcula `elapsed = now - picked_at`.
  2. Para cada horizonte h en [7, 14, 30, 60, 90]:
     - Si elapsed >= h Y no existe BacktestResult(pick_id, horizon_days=h):
       descarga el precio historico en t0+h dias y calcula return + alpha.
  3. Marca pick.backtested = True cuando se evalua el horizonte 90.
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

from collectors.crypto_collector import _HEADERS, _LIMITER, COINGECKO_BASE
from storage.db import (
    AssetAnalysis,
    BacktestResult,
    ShadowResult,
    TopPick,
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
    """
    OHLCV diario de [start-5d, end+5d] en UNA descarga (antes se hacia una
    llamada a Yahoo por cada horizonte + otra para el path: hasta 6 por pick).
    Devuelve None si no hay datos.
    """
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
    """
    Open de la PRIMERA sesion con fecha >= when. Es la ENTRADA EJECUTABLE:
    el pipeline decide antes de la apertura (07:00 Madrid), asi que el primer
    precio al que se puede comprar es la apertura de esa sesion. Medir desde
    el cierre previo (entry_price del pick) regala el gap de apertura, que en
    catalyst plays es justo donde se concentra el movimiento.
    """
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


def _crypto_price_on(coin_id: str, target_date: datetime) -> Optional[float]:
    """Precio de la crypto en `target_date` via CoinGecko /coins/{id}/history."""
    try:
        _LIMITER.acquire()
        # CoinGecko exige formato dd-mm-yyyy
        date_str = target_date.strftime("%d-%m-%Y")
        resp = requests.get(
            f"{COINGECKO_BASE}/coins/{coin_id}/history",
            params={"date": date_str, "localization": "false"},
            headers=_HEADERS,
            timeout=15,
        )
        if resp.status_code == 429:
            logger.warning("CoinGecko 429 on history, skipping %s @ %s", coin_id, date_str)
            return None
        resp.raise_for_status()
        data = resp.json()
        return float(data.get("market_data", {}).get("current_price", {}).get("usd") or 0) or None
    except Exception as exc:
        logger.warning("crypto price %s @ %s failed: %s", coin_id, target_date.date(), exc)
        return None


def _hit_flags_from_extremes(
    path_high: Optional[float],
    path_low: Optional[float],
    target_level: Optional[float],
    stop_level: Optional[float],
) -> tuple[Optional[bool], Optional[bool]]:
    """
    (hit_target, hit_stop) mirando los extremos del PATH, no solo el cierre
    final. (None, None) si el path no se pudo resolver. Funcion pura (testeable).
    """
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
    """
    Return % del benchmark con la MISMA convencion que los picks: entrada en
    el Open de la primera sesion >= start (simetria con la entrada ejecutable)
    y salida en el Close mas cercano a end. Bruto (el coste se descuenta fuera).
    """
    entry = _first_open_on_or_after(bench_hist, start)
    exit_p = _close_nearest(bench_hist, end)
    if not entry or not exit_p:
        return None
    return round((exit_p / entry - 1) * 100, 2)


# ============================================================
# Realismo: costes de transaccion + delisting (Block D)
# ============================================================
def _round_trip_cost_pct(asset_type: str, bt_cfg: dict) -> float:
    """Coste total ida+vuelta en % (comision + slippage), por tipo de activo."""
    commission = float(bt_cfg.get("commission_bps_per_side", 5))
    if asset_type == "crypto":
        slippage = float(bt_cfg.get("slippage_bps_crypto", 40))
    else:
        slippage = float(bt_cfg.get("slippage_bps_stock", 25))
    return 2 * (commission + slippage) / 100.0   # bps -> %, x2 (dos lados)


def _benchmark_cost_pct(bt_cfg: dict) -> float:
    """Coste ida+vuelta del benchmark (ETF liquido: friccion minima)."""
    commission = float(bt_cfg.get("commission_bps_per_side", 5))
    slippage = float(bt_cfg.get("slippage_bps_benchmark", 2))
    return 2 * (commission + slippage) / 100.0


def _is_delisted_stock(ticker: str) -> bool:
    """
    True si el ticker no tiene NINGUN dato de precio reciente en Yahoo (proxy de
    delisting/quiebra). Distingue un fallo transitorio de la API (ticker vivo ->
    reintentar luego) de un ticker realmente muerto (-> contarlo como perdida en
    vez de borrarlo de las stats, que es lo que generaba survivorship bias).

    OJO: es solo la PRIMERA mitad del check. Yahoo da falsos positivos (nombres
    halted-pero-vivos, hipos de la API). El -100% NO se graba con esto solo; debe
    pasar el desempate de Alpha Vantage (_alpha_vantage_confirms_delisting).
    """
    try:
        # Ventana de 1 mes: un ticker realmente muerto no tiene NADA; uno vivo casi
        # seguro si (mas robusto que 7d ante festivos / nombres poco liquidos).
        hist = yf.Ticker(ticker).history(period="1mo", auto_adjust=True)
        return hist is None or hist.empty
    except Exception:
        return False   # ante la duda NO marcamos delisting (evita falsos -100%)


_AV_QUOTE_URL = "https://www.alphavantage.co/query"


def _alpha_vantage_confirms_delisting(ticker: str) -> Optional[bool]:
    """
    Oraculo de DESEMPATE para el delisting. Cuando Yahoo (_is_delisted_stock)
    marca un stock como muerto, NO grabamos el -100% hasta que Alpha Vantage lo
    confirme: un solo falso -100% corromperia Sortino/MaxDrawdown y contaminaria
    el auto-reweight dominical.

    Usa el endpoint GLOBAL_QUOTE (la ALPHA_VANTAGE_KEY estaba reservada sin uso):
    para un ticker vivo devuelve "Global Quote" con precio; para uno delisted/
    invalido devuelve "Global Quote" vacio {}.

    Devuelve:
      True  -> AV confirma delisting (quote vacio)            -> grabar la perdida
      False -> AV ve el ticker cotizando (tiene precio > 0)   -> falso positivo Yahoo
      None  -> no se puede determinar (sin key, rate-limit,   -> NO grabar, reintentar
               error de red): ante la duda NUNCA grabamos -100%
    """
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

    # Rate-limit ("Note"/"Information") o error de la API -> no concluyente.
    for k in ("Note", "Information", "Error Message"):
        if k in data:
            logger.warning("Alpha Vantage no concluyente para %s (%s)", ticker, k)
            return None

    quote = data.get("Global Quote")
    if not isinstance(quote, dict):
        return None
    if not quote:                      # {} = sin cotizacion -> delisting confirmado
        return True
    try:                               # tiene precio -> sigue vivo (precio <= 0 = muerto)
        return float(quote.get("05. price")) <= 0
    except (TypeError, ValueError):
        return None


# ============================================================
# Configuracion
# ============================================================
def _load_config(path: str = "config/watchlist.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# Logica principal
# ============================================================
def _existing_horizons(session, pick_id: int) -> set[int]:
    rows = session.query(BacktestResult.horizon_days).filter_by(pick_id=pick_id).all()
    return {r[0] for r in rows if r[0] is not None}


def run_pending_backtests(config_path: str = "config/watchlist.yaml") -> int:
    """
    Evalua todos los picks pendientes a multiples horizontes.
    Devuelve el numero total de (pick, horizonte) evaluados.
    """
    cfg = _load_config(config_path)
    bt_cfg = cfg.get("backtesting", {})
    # Default IWM (Russell 2000) -- alineado con la filosofia scout small-cap.
    # Antes era SPY por defecto, lo que daba alpha "demasiado bueno" si el
    # YAML perdia la clave (un small-cap suele batir al SPY pero no al IWM).
    benchmark = bt_cfg.get("benchmark", "IWM")
    delisting_loss_pct = float(bt_cfg.get("delisting_loss_pct", -100.0))
    bench_cost = _benchmark_cost_pct(bt_cfg)

    now = datetime.utcnow()
    total_evaluated = 0
    # Cache del desempate de delisting por ticker dentro de ESTE run: evita
    # repetir la llamada a Alpha Vantage en los 5 horizontes del mismo pick
    # (free tier ~25 req/dia). Optional[bool]: True/False/None (ver helper).
    av_cache: dict[str, Optional[bool]] = {}
    # ENTRADA EJECUTABLE (Fase 1): 1 descarga de historia por ticker (antes:
    # 1 por horizonte + 1 para el path) y benchmark descargado UNA vez.
    hist_cache: dict[str, Optional[pd.DataFrame]] = {}
    bench_hist: Optional[pd.DataFrame] = None

    with get_session() as session:
        # Picks que aun no han completado todos los horizontes
        candidates = (
            session.query(TopPick)
            .filter(TopPick.entry_price > 0)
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
                continue   # ni siquiera el horizonte mas corto se cumple

            already = _existing_horizons(session, pick.id)
            pending = [h for h in HORIZONS if elapsed >= h and h not in already]
            if not pending:
                # marca como completamente backtested si los 5 horizontes estan hechos
                if len(already) >= len(HORIZONS) and not pick.backtested:
                    pick.backtested = True
                continue

            # % de stop/target implicitos en el pick (definidos sobre su entry
            # de cierre previo); se re-aplican sobre la entrada ejecutable para
            # que los niveles reflejen lo que haria un trader con su fill real.
            target_frac = (
                (pick.target_price / pick.entry_price - 1)
                if (pick.target_price and pick.entry_price) else None
            )
            stop_frac = (
                (pick.stop_loss / pick.entry_price - 1)
                if (pick.stop_loss and pick.entry_price) else None
            )

            # Entrada ejecutable: Open de la primera sesion tras el pick (stocks).
            hist: Optional[pd.DataFrame] = None
            eff_entry = pick.entry_price
            entry_is_exec = False
            if pick.asset_type != "crypto":
                if pick.ticker not in hist_cache:
                    hist_cache[pick.ticker] = _fetch_history(pick.ticker, pick.picked_at, now)
                hist = hist_cache[pick.ticker]
                open_entry = _first_open_on_or_after(hist, pick.picked_at)
                if open_entry:
                    eff_entry = open_entry
                    entry_is_exec = True

            target_level = eff_entry * (1 + target_frac) if target_frac is not None else None
            stop_level = eff_entry * (1 + stop_frac) if stop_frac is not None else None

            evaluated_in_round: set[int] = set()
            for h in pending:
                target_date = pick.picked_at + timedelta(days=h)
                if pick.asset_type == "crypto":
                    exit_price = _crypto_price_on(pick.ticker, target_date)
                else:
                    exit_price = _close_nearest(hist, target_date)

                # Tambien usamos hit_target/hit_stop intra-periodo si la API lo
                # permite (path-dependent simplificado: si en cualquier momento
                # entre picked_at y target_date el precio toco el target/stop,
                # marcamos el flag, ademas del check al final).
                if not exit_price:
                    # Survivorship fix (Block D): si es un STOCK realmente muerto
                    # (sin datos recientes en Yahoo), lo contamos como PERDIDA en
                    # vez de saltarlo (saltarlo lo borraba de las stats e inflaba
                    # los resultados). Crypto y fallos transitorios -> skip/retry.
                    if pick.asset_type != "crypto" and _is_delisted_stock(pick.ticker):
                        # Desempate Alpha Vantage: SOLO grabamos el -100% si AV
                        # CONFIRMA el delisting. Sin confirmacion (sin key,
                        # rate-limit, o AV ve el ticker aun cotizando) lo tratamos
                        # como fallo transitorio -> skip/retry. Un solo falso
                        # -100% corromperia Sortino/MaxDD y el auto-reweight.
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
                            continue   # NO sumamos a evaluated_in_round -> reintento
                        # Bug #4: si el pick definia un stop POR DEBAJO del entry, el
                        # trader habria salido en el stop (orden permanente) ANTES del
                        # -100%. El return realizado honra ese stop; el -100% pleno
                        # solo aplica si no hay stop (quiebra sin proteccion). El
                        # raw_return_pct sigue siendo el buy&hold-a-cero (-100%) para
                        # poder comparar. Sin esto, el -100% inflaba la cola de
                        # perdidas y contaminaba Sortino/MaxDD/auto-reweight.
                        if stop_frac is not None and stop_frac < 0:
                            realized_pct = round(stop_frac * 100, 2)
                            cost = _round_trip_cost_pct(pick.asset_type, bt_cfg)
                            realized_net_pct = round(realized_pct - cost, 2)
                            exit_price = round(eff_entry * (1 + stop_frac), 4)
                        else:
                            realized_net_pct = delisting_loss_pct
                            exit_price = round(
                                eff_entry * (1 + delisting_loss_pct / 100), 4)
                        bench_gross = _benchmark_window_return(
                            bench_hist, pick.picked_at, target_date)
                        bench_net = (round(bench_gross - bench_cost, 2)
                                     if bench_gross is not None else None)
                        alpha = (round(realized_net_pct - bench_net, 2)
                                 if bench_net is not None else None)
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
                        logger.warning(
                            "Backtest %s h=%dd: DELISTED confirmado por Alpha Vantage "
                            "-> realizado %+.1f%% (raw %+.1f%%, survivorship fix)",
                            pick.ticker, h, realized_net_pct, delisting_loss_pct,
                        )
                        continue
                    logger.warning("No price for %s @ h=%d (transitorio/crypto)", pick.ticker, h)
                    # NO sumamos a evaluated_in_round -> el pick volvera a
                    # intentar este horizonte en el proximo run de backtest.
                    continue

                # Return buy&hold al cierre del horizonte, desde la ENTRADA
                # EJECUTABLE (sin stop/target).
                raw_return_pct = round(((exit_price / eff_entry) - 1) * 100, 2)

                # Path-dependent: si el activo toco target/stop entre picked_at
                # y target_date, marcamos el flag. Mas realista que solo el
                # check del exit_price (un activo puede haber subido +50%
                # antes de retroceder a +5% al final del horizonte).
                # Niveles re-derivados sobre la entrada ejecutable.
                if pick.asset_type == "crypto":
                    path_target, path_stop = None, None
                else:
                    p_high, p_low = _path_extremes(hist, pick.picked_at, target_date)
                    path_target, path_stop = _hit_flags_from_extremes(
                        p_high, p_low, target_level, stop_level,
                    )
                path_resolved = path_target is not None and path_stop is not None

                # Flags finales: si el path no se pudo resolver (crypto o API
                # caida) caemos al check del precio final.
                hit_target = (
                    path_target if path_target is not None
                    else (target_level is not None and exit_price >= target_level)
                )
                hit_stop = (
                    path_stop if path_stop is not None
                    else (stop_level is not None and exit_price <= stop_level)
                )

                # Return REALIZADO honrando la gestion de riesgo definida en el
                # pick (en % sobre la entrada ejecutable). Si pudimos resolver
                # el path intra-periodo (stocks):
                #   - stop tocado  -> salimos en el nivel de stop
                #   - target tocado -> salimos en el nivel de target
                #   - ambos tocados -> asumimos STOP primero (convencion
                #     conservadora: con velas diarias no sabemos el orden, y
                #     sobreestimar ganancias es peor para un scout que ya
                #     asume volatilidad).
                # Sin path resoluble usamos el return buy&hold (no podemos
                # modelar salidas intra-periodo en crypto via /history).
                realized_return_pct = raw_return_pct
                if path_resolved:
                    if hit_stop and stop_frac is not None:
                        realized_return_pct = round(stop_frac * 100, 2)
                    elif hit_target and target_frac is not None:
                        realized_return_pct = round(target_frac * 100, 2)

                # Realismo (Block D): el return guardado es NETO de friccion
                # (comision + slippage ida y vuelta). raw_return_pct se mantiene
                # BRUTO para poder comparar el coste de la friccion.
                cost = _round_trip_cost_pct(pick.asset_type, bt_cfg)
                realized_net_pct = round(realized_return_pct - cost, 2)

                # Benchmark con la MISMA convencion de entrada (Open) y una
                # sola descarga por run.
                bench_gross = _benchmark_window_return(
                    bench_hist, pick.picked_at, target_date)
                bench_net = (round(bench_gross - bench_cost, 2)
                             if bench_gross is not None else None)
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
                logger.info(
                    "Backtest %s h=%dd: entry=%.2f%s exit=%.2f net=%+.2f%% "
                    "(raw=%+.2f%% cost=%.2f%%) alpha=%s hit_target=%s hit_stop=%s",
                    pick.ticker, h, eff_entry,
                    " (open ejecutable)" if entry_is_exec else " (cierre previo)",
                    exit_price,
                    realized_net_pct, raw_return_pct, cost, alpha, hit_target, hit_stop,
                )

            # Solo marcamos backtested=True si TODOS los horizontes tienen precio
            # (evita marcar un pick como completo cuando faltan datos).
            updated_horizons = already.union(evaluated_in_round)
            if len(updated_horizons) >= len(HORIZONS):
                pick.backtested = True

    # Shadow-tracking (Fase 1): evalua TODOS los analizados, no solo picks.
    # Se corre antes del auto-reweight para que este aprenda de la muestra
    # completa (descensurada) en cuanto haya datos.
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
        # Tras un backtest, intenta recalcular pesos automaticamente
        try:
            from analysis.performance import auto_reweight
            auto_reweight()
        except Exception as exc:
            logger.warning("Auto-reweight skipped: %s", exc)

    return total_evaluated


# ============================================================
# Shadow-tracking (Fase 1): retorno forward de TODOS los analizados
# ============================================================
def _crypto_price_series(coin_id: str, days: int) -> Optional[pd.Series]:
    """Serie DIARIA de precios del coin via /market_chart (UNA llamada)."""
    from collectors.crypto_collector import fetch_crypto_market_chart

    chart = fetch_crypto_market_chart(coin_id, days=days)
    prices = (chart or {}).get("prices") or []
    if not prices:
        return None
    s = pd.Series(
        [p[1] for p in prices],
        index=pd.to_datetime([p[0] for p in prices], unit="ms"),
    )
    return s.resample("1D").last().dropna()


def _series_nearest(s: Optional[pd.Series], when: datetime, tolerance_days: int = 3) -> Optional[float]:
    """Valor de la serie mas cercano a `when` (±tolerance_days)."""
    if s is None or s.empty:
        return None
    try:
        target = pd.Timestamp(when.date() if hasattr(when, "date") else when)
        deltas = (s.index - target).to_series().abs()
        i = deltas.argmin()
        if deltas.iloc[i] > pd.Timedelta(days=tolerance_days):
            return None
        v = s.iloc[i]
        return float(v) if v and v > 0 else None
    except Exception:
        return None


def run_shadow_backtests(config_path: str = "config/watchlist.yaml", max_rows: int = 800) -> int:
    """
    Evalua el retorno forward buy&hold (neto de friccion, SIN stops/targets) de
    TODOS los activos analizados, a los mismos horizontes que los picks.

    Por que (Fase 1, produccion 2026-07):
      1. Descensura el aprendizaje: la correlacion score~retorno se calculaba
         solo sobre los picks elegidos (muestra censurada por el selector).
      2. ~10x mas muestra por dia -> validacion estadistica meses antes.
      3. Permite medir si la sintesis y el critico anaden valor sobre el
         composite puro (compute_selection_value / compute_critic_scorecard).

    Benchmark: IWM para stocks y BTC para crypto (la referencia justa de cada
    universo). LIMITACION conocida: los activos sin precio se saltan y se
    reintentan; un stock delisted solo se graba como -100% si Alpha Vantage
    lo confirma (mismo oraculo que los picks).
    """
    cfg = _load_config(config_path)
    bt_cfg = cfg.get("backtesting", {})
    benchmark = bt_cfg.get("benchmark", "IWM")
    delisting_loss_pct = float(bt_cfg.get("delisting_loss_pct", -100.0))
    bench_cost = _benchmark_cost_pct(bt_cfg)

    now = datetime.utcnow()
    total = 0
    hist_cache: dict[str, Optional[pd.DataFrame]] = {}
    crypto_cache: dict[str, Optional[pd.Series]] = {}
    av_cache: dict[str, Optional[bool]] = {}
    btc_series: Optional[pd.Series] = None
    btc_loaded = False

    with get_session() as session:
        rows = (
            session.query(AssetAnalysis)
            .filter(AssetAnalysis.price_at_analysis > 0)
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
        max_days_back = min(365, (now - oldest).days + 8)

        for a in rows:
            elapsed = (now - a.analyzed_at).days
            pending = [h for h in HORIZONS if elapsed >= h and (a.id, h) not in done]
            if not pending:
                continue

            cost = _round_trip_cost_pct(a.asset_type, bt_cfg)

            if a.asset_type == "crypto":
                if a.ticker not in crypto_cache:
                    crypto_cache[a.ticker] = _crypto_price_series(a.ticker, max_days_back)
                series = crypto_cache[a.ticker]
                if not btc_loaded:
                    btc_series = _crypto_price_series("bitcoin", max_days_back)
                    btc_loaded = True
                eff_entry = a.price_at_analysis      # 24/7: ya ejecutable
                exec_e = None
                hist = None
            else:
                if a.ticker not in hist_cache:
                    hist_cache[a.ticker] = _fetch_history(a.ticker, a.analyzed_at, now)
                hist = hist_cache[a.ticker]
                exec_e = _first_open_on_or_after(hist, a.analyzed_at)
                eff_entry = exec_e or a.price_at_analysis
                series = None

            for h in pending:
                tdate = a.analyzed_at + timedelta(days=h)
                if a.asset_type == "crypto":
                    exit_p = _series_nearest(series, tdate)
                    bench_ret = None
                    b0 = _series_nearest(btc_series, a.analyzed_at)
                    b1 = _series_nearest(btc_series, tdate)
                    if b0 and b1:
                        bench_ret = round((b1 / b0 - 1) * 100 - bench_cost, 2)
                else:
                    exit_p = _close_nearest(hist, tdate)
                    bg = _benchmark_window_return(bench_hist, a.analyzed_at, tdate)
                    bench_ret = round(bg - bench_cost, 2) if bg is not None else None

                if not exit_p or not eff_entry:
                    # Sin precio: survivorship fix con el mismo oraculo que los
                    # picks (solo -100% si Alpha Vantage confirma el delisting).
                    if (a.asset_type != "crypto" and eff_entry
                            and _is_delisted_stock(a.ticker)):
                        if a.ticker not in av_cache:
                            av_cache[a.ticker] = _alpha_vantage_confirms_delisting(a.ticker)
                        if av_cache[a.ticker] is True:
                            session.add(ShadowResult(
                                analysis_id=a.id, run_id=a.run_id, ticker=a.ticker,
                                asset_type=a.asset_type, horizon_days=h,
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
                    continue   # transitorio -> se reintenta en el proximo backtest

                ret = round((exit_p / eff_entry - 1) * 100 - cost, 2)
                alpha = round(ret - bench_ret, 2) if bench_ret is not None else None
                session.add(ShadowResult(
                    analysis_id=a.id, run_id=a.run_id, ticker=a.ticker,
                    asset_type=a.asset_type, horizon_days=h,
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

    lines += ["", "## Detalle reciente", "",
              "| Ticker | Horizonte | Entry | Exit | Ret % | Alpha % | Target | Stop |",
              "|--------|-----------|-------|------|-------|---------|--------|------|"]
    for r in results[:50]:
        lines.append(
            f"| {r.ticker} | {r.horizon_days}d | {r.entry_price:.2f} | {r.exit_price:.2f} "
            f"| {r.return_pct:+.2f} | {r.alpha_pct if r.alpha_pct is not None else 'N/A'} "
            f"| {'YES' if r.hit_target else 'no'} | {'YES' if r.hit_stop_loss else 'no'} |"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Backtest summary -> %s", path)

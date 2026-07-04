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
from storage.db import BacktestResult, TopPick, get_session

logger = logging.getLogger(__name__)

HORIZONS = [7, 14, 30, 60, 90]


# ============================================================
# Precios historicos
# ============================================================
def _stock_price_on(ticker: str, target_date: datetime) -> Optional[float]:
    """Precio de cierre del stock en `target_date` (toma la vela mas cercana)."""
    try:
        # Tomamos +-3 dias para cubrir fines de semana / festivos
        start = (target_date - timedelta(days=3)).strftime("%Y-%m-%d")
        end = (target_date + timedelta(days=3)).strftime("%Y-%m-%d")
        hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
        if hist.empty:
            return None
        # Busca la fecha mas cercana a target_date
        hist.index = hist.index.tz_localize(None) if hist.index.tz else hist.index
        deltas = (hist.index - target_date).to_series().abs()
        nearest = hist.iloc[deltas.argmin()]
        return float(nearest["Close"])
    except Exception as exc:
        logger.warning("stock price %s @ %s failed: %s", ticker, target_date.date(), exc)
        return None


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


def _path_hit_flags(pick, start: datetime, end: datetime) -> tuple[Optional[bool], Optional[bool]]:
    """
    Devuelve (hit_target, hit_stop) MIRANDO EL PATH entre `start` y `end`,
    no solo el precio final. En small-cap es comun ver +60% intra-mes que
    luego retrocede a +5% al cierre; queremos saber si llego al target.

    Devuelve (None, None) si no podemos resolver el path (p.ej. crypto via
    /history que es 1 punto/dia y muy costoso, o si la API falla).

    Solo soporta stocks por ahora (crypto path lookup gastaria mucho rate-limit).
    """
    if pick.asset_type == "crypto":
        return None, None
    if not (pick.target_price or pick.stop_loss):
        return False, False
    try:
        hist = yf.Ticker(pick.ticker).history(
            start=start.strftime("%Y-%m-%d"),
            # end es EXCLUSIVO en yfinance: +1d incluye la vela de target_date.
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True,
        )
        if hist is None or hist.empty:
            return None, None
        hist.index = hist.index.tz_localize(None) if hist.index.tz else hist.index
        # Bug #3: recortar EXACTAMENTE a [picked_at, target_date]. El padding
        # anterior (start-1d .. end+1d sin recorte) dejaba que un target/stop
        # tocado el dia ANTES del pick o el dia DESPUES del horizonte contara como
        # hit -> fuga de look-back/look-ahead en hit_target_rate / hit_stop_rate.
        lo = pd.Timestamp(start.date())
        hi = pd.Timestamp(end.date())
        hist = hist.loc[(hist.index >= lo) & (hist.index <= hi)]
        if hist.empty:
            return None, None
        # High maximo / Low minimo en el periodo
        path_high = float(hist["High"].max())
        path_low = float(hist["Low"].min())
        hit_t = (
            pick.target_price is not None
            and path_high >= pick.target_price
        )
        hit_s = (
            pick.stop_loss is not None
            and path_low <= pick.stop_loss
        )
        return hit_t, hit_s
    except Exception as exc:
        logger.debug("path_hit_flags %s failed: %s", pick.ticker, exc)
        return None, None


def _benchmark_return(benchmark: str, start: datetime, end: datetime) -> Optional[float]:
    """Return % del benchmark entre dos fechas."""
    try:
        hist = yf.Ticker(benchmark).history(
            start=(start - timedelta(days=3)).strftime("%Y-%m-%d"),
            end=(end + timedelta(days=3)).strftime("%Y-%m-%d"),
            auto_adjust=True,
        )
        if len(hist) < 2:
            return None
        hist.index = hist.index.tz_localize(None) if hist.index.tz else hist.index
        start_price = float(hist.iloc[(hist.index - start).to_series().abs().argmin()]["Close"])
        end_price   = float(hist.iloc[(hist.index - end).to_series().abs().argmin()]["Close"])
        return round(((end_price / start_price) - 1) * 100, 2)
    except Exception as exc:
        logger.warning("benchmark return failed: %s", exc)
        return None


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

    with get_session() as session:
        # Picks que aun no han completado todos los horizontes
        candidates = (
            session.query(TopPick)
            .filter(TopPick.entry_price > 0)
            .order_by(TopPick.picked_at.desc())
            .all()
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

            evaluated_in_round: set[int] = set()
            for h in pending:
                target_date = pick.picked_at + timedelta(days=h)
                if pick.asset_type == "crypto":
                    exit_price = _crypto_price_on(pick.ticker, target_date)
                else:
                    exit_price = _stock_price_on(pick.ticker, target_date)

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
                        if (pick.stop_loss and pick.entry_price
                                and pick.stop_loss < pick.entry_price):
                            realized_pct = round(
                                (pick.stop_loss / pick.entry_price - 1) * 100, 2)
                            cost = _round_trip_cost_pct(pick.asset_type, bt_cfg)
                            realized_net_pct = round(realized_pct - cost, 2)
                            exit_price = round(pick.stop_loss, 4)
                        else:
                            realized_net_pct = delisting_loss_pct
                            exit_price = round(
                                pick.entry_price * (1 + delisting_loss_pct / 100), 4)
                        bench_gross = _benchmark_return(benchmark, pick.picked_at, target_date)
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

                # Return buy&hold al cierre del horizonte (sin stop/target).
                raw_return_pct = round(((exit_price / pick.entry_price) - 1) * 100, 2)

                # Path-dependent: si el activo toco target/stop entre picked_at
                # y target_date, marcamos el flag. Mas realista que solo el
                # check del exit_price (un activo puede haber subido +50%
                # antes de retroceder a +5% al final del horizonte).
                path_target, path_stop = _path_hit_flags(
                    pick, pick.picked_at, target_date,
                )
                path_resolved = path_target is not None and path_stop is not None

                # Flags finales: si el path no se pudo resolver (crypto o API
                # caida) caemos al check del precio final.
                hit_target = (
                    path_target if path_target is not None
                    else (pick.target_price is not None and exit_price >= pick.target_price)
                )
                hit_stop = (
                    path_stop if path_stop is not None
                    else (pick.stop_loss is not None and exit_price <= pick.stop_loss)
                )

                # Return REALIZADO honrando la gestion de riesgo definida en el
                # pick. Si pudimos resolver el path intra-periodo (stocks):
                #   - stop tocado  -> salimos en stop_loss
                #   - target tocado -> salimos en target_price
                #   - ambos tocados -> asumimos STOP primero (convencion
                #     conservadora: con velas diarias no sabemos el orden, y
                #     sobreestimar ganancias es peor para un scout que ya
                #     asume volatilidad).
                # Sin path resoluble usamos el return buy&hold (no podemos
                # modelar salidas intra-periodo en crypto via /history).
                realized_return_pct = raw_return_pct
                if path_resolved:
                    if hit_stop and pick.stop_loss:
                        realized_return_pct = round(
                            (pick.stop_loss / pick.entry_price - 1) * 100, 2
                        )
                    elif hit_target and pick.target_price:
                        realized_return_pct = round(
                            (pick.target_price / pick.entry_price - 1) * 100, 2
                        )

                # Realismo (Block D): el return guardado es NETO de friccion
                # (comision + slippage ida y vuelta). raw_return_pct se mantiene
                # BRUTO para poder comparar el coste de la friccion.
                cost = _round_trip_cost_pct(pick.asset_type, bt_cfg)
                realized_net_pct = round(realized_return_pct - cost, 2)

                bench_gross = _benchmark_return(benchmark, pick.picked_at, target_date)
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
                    "Backtest %s h=%dd: entry=%.2f exit=%.2f net=%+.2f%% "
                    "(raw=%+.2f%% cost=%.2f%%) alpha=%s hit_target=%s hit_stop=%s",
                    pick.ticker, h, pick.entry_price, exit_price,
                    realized_net_pct, raw_return_pct, cost, alpha, hit_target, hit_stop,
                )

            # Solo marcamos backtested=True si TODOS los horizontes tienen precio
            # (evita marcar un pick como completo cuando faltan datos).
            updated_horizons = already.union(evaluated_in_round)
            if len(updated_horizons) >= len(HORIZONS):
                pick.backtested = True

    if total_evaluated > 0:
        _dump_summary()
        # Tras un backtest, intenta recalcular pesos automaticamente
        try:
            from analysis.performance import auto_reweight
            auto_reweight()
        except Exception as exc:
            logger.warning("Auto-reweight skipped: %s", exc)

    return total_evaluated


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

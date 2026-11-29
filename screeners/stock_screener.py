"""
Stock screener dinamico.

Toma el universo base (config/universe.yaml) y aplica filtros cuantitativos
para devolver UNICAMENTE los candidatos que cumplen criterios de small-cap
con momentum / catalizador / breakout temprano.

Filosofia:
  - No analizar 150 tickers cada dia con LLMs (caro y ruidoso).
  - Filtrar primero con Python a 20-30 finalistas con potencial real.
  - Premiar VOLUMEN ANOMALO mas que tendencias maduras.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


# ============================================================
# Carriles de DESCUBRIMIENTO (fix del cuello de botella de recall)
# ------------------------------------------------------------
# El screener pasaba de un UNICO gate de momentum sobre un universo estatico.
# Senales reales (insiders Form 4, squeeze de short interest, sorpresa de
# beneficios) solo ENRIQUECIAN a los finalistas: no podian DESCUBRIR nombres.
# Ahora el descubrimiento es una UNION (OR) de carriles independientes:
#   momentum  OR  residual-momentum  OR  squeeze  OR  insider-cluster  OR  SUE
# Cada carril extra degrada con elegancia (sin SEC identity / si la API falla
# simplemente no aporta candidatos) y es configurable en watchlist.yaml.
# ============================================================


def _naive_daily_series(ret) -> pd.Series:
    """
    Serie con indice de FECHA naive (sin tz ni hora). Sin esto, alinear una
    accion europea (indice tz Europe/Amsterdam) contra SPY (America/New_York)
    por timestamp exacto daba interseccion vacia -> residual None en silencio
    para todo el universo europeo.
    """
    s = pd.Series(ret)
    if isinstance(s.index, pd.DatetimeIndex):
        idx = s.index
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s = pd.Series(s.to_numpy(), index=idx.normalize())
    return s


def compute_residual_momentum(
    stock_ret, bench_ret, skip: int = 21, formation: int = 105
) -> Optional[float]:
    """
    Momentum RESIDUAL (Blitz, Huij & Martens 2011): retorno idiosincratico
    acumulado tras descontar la exposicion beta al mercado, saltando el ultimo
    mes (`skip`) para no contaminar con el reversal de corto plazo.

      1. Alinea los retornos diarios stock~benchmark por fecha (naive).
      2. OLS  stock = alpha + beta*bench  sobre la ventana COMPLETA (analogo a
         los 36 meses de estimacion del paper).
      3. Suma de residuales SOLO en la ventana de FORMACION: los `formation`
         dias previos al skip (analogo al tramo t-12..t-2 del paper).

    FIX (auditoria 2026-07): la version anterior acumulaba los residuales sobre
    TODO menos el skip. Con OLS con intercepto la suma de residuales de la
    ventana completa es 0 por construccion, asi que sum(formacion) era
    EXACTAMENTE -sum(skip): la "senal" media el residual del ultimo mes con el
    signo cambiado (un reversal contrarian), premiando nombres que acababan de
    hundirse idiosincraticamente y rechazando a los lideres recientes -- lo
    contrario del momentum residual del paper. Con la formacion como subventana
    reciente (~5 meses) frente a una estimacion mas larga (~1 anyo), la
    degeneracion desaparece y la senal recupera el sentido original.

    Devuelve el retorno idiosincratico acumulado en %, o None si no hay
    historial suficiente (se exigen >= 60 dias de estimacion ademas de
    formation + skip; con period="1y" del screener sobra).
    """
    if hasattr(stock_ret, "index") and hasattr(bench_ret, "index"):
        joined = pd.concat(
            [_naive_daily_series(stock_ret), _naive_daily_series(bench_ret)],
            axis=1, join="inner",
        ).dropna()
        s = joined.iloc[:, 0].to_numpy(dtype=float)
        b = joined.iloc[:, 1].to_numpy(dtype=float)
    else:
        n = min(len(stock_ret), len(bench_ret))
        s = np.asarray(list(stock_ret)[-n:], dtype=float)
        b = np.asarray(list(bench_ret)[-n:], dtype=float)

    skip = max(skip, 0)
    # Estimacion minima: 60 dias ADEMAS de la formacion y el skip.
    if len(s) < formation + skip + 60:
        return None

    # Beta/alpha sobre la ventana COMPLETA (incluye formacion y skip).
    a = np.vstack([b, np.ones_like(b)]).T
    beta, alpha = np.linalg.lstsq(a, s, rcond=None)[0]
    resid = s - (beta * b + alpha)
    # Acumular residuales SOLO en la subventana de formacion (excluye el skip).
    window = resid[-(formation + skip):-skip] if skip > 0 else resid[-formation:]
    return round(float(np.sum(window)) * 100, 2)


@dataclass
class StockCandidate:
    """Resultado del primer pase de screening."""
    ticker: str
    name: str
    market_cap: float
    price: float
    avg_volume: float
    volume_today: Optional[float]
    return_1mo: Optional[float]
    return_3mo: Optional[float]
    volume_spike: Optional[float]   # vol hoy / avg 20d
    rsi_14: Optional[float]
    pct_from_52w_high: Optional[float]
    pct_from_52w_low: Optional[float]
    sector: str
    why_passed: list[str]            # razones por las que el screener lo selecciono
    momentum_score: float            # 0-100, ordenacion final
    residual_momentum: Optional[float] = None  # retorno idiosincratico acumulado (%)
    avg_dollar_volume: Optional[float] = None  # liquidez real diaria en USD
    from_signal_lane: bool = False             # rescatado por carril ortogonal (squeeze/insider/SUE/residual)
    signal_payload: dict = field(default_factory=dict)  # datos ya descargados (FINRA/Form4/SUE)


def _compute_screen_data(hist, market_cap: Optional[float], bench_close=None) -> Optional[dict]:
    """
    Calcula el dict de criterios de screening a partir de un DataFrame OHLCV
    (Open/High/Low/Close/Volume). PURO: no toca la red. Lo usan tanto el path
    yfinance (_fetch_screen_data) como el path del store local (Polygon).

    `market_cap` puede ser None (path Polygon: grouped daily no lo trae; el
    filtro de tamano se aplica luego, sobre los finalistas).
    """
    try:
        if hist is None or hist.empty or len(hist) < 22:
            return None

        price = float(hist["Close"].iloc[-1])
        avg_vol_20 = float(hist["Volume"].tail(20).mean())
        avg_dollar_vol_20 = float((hist["Close"].tail(20) * hist["Volume"].tail(20)).mean())
        last_vol = float(hist["Volume"].iloc[-1])
        return_1mo = (price / float(hist["Close"].iloc[-22]) - 1) * 100 if len(hist) >= 22 else None
        # 3 meses ~ 63 dias bursatiles. Usamos -63 si hay datos suficientes.
        return_3mo = (
            (price / float(hist["Close"].iloc[-63]) - 1) * 100
            if len(hist) >= 63 else None
        )
        # 52w high/low REAL. Limitamos al ultimo ano para evitar drift.
        win = hist.tail(252) if len(hist) > 252 else hist
        high_52w = float(win["High"].max())
        low_52w  = float(win["Low"].min())

        # RSI 14 rapido (no necesitamos pandas-ta aqui)
        delta = hist["Close"].diff().dropna()
        up = delta.clip(lower=0).rolling(14).mean()
        down = (-delta.clip(upper=0)).rolling(14).mean()
        rs = up / down.replace(0, 1e-9)
        rsi_14 = float((100 - (100 / (1 + rs))).iloc[-1])

        # Momentum residual (carril de descubrimiento). Solo si hay benchmark.
        residual_momentum = None
        if bench_close is not None:
            try:
                stock_ret = hist["Close"].pct_change().dropna()
                bench_ret = pd.Series(bench_close).pct_change().dropna()
                residual_momentum = compute_residual_momentum(stock_ret, bench_ret)
            except Exception:
                residual_momentum = None

        return {
            "price": price,
            "avg_volume": avg_vol_20,
            "avg_dollar_volume": avg_dollar_vol_20,
            "volume_today": last_vol,
            "return_1mo": return_1mo,
            "return_3mo": return_3mo,
            "volume_spike": last_vol / avg_vol_20 if avg_vol_20 > 0 else None,
            "rsi_14": rsi_14 if not math.isnan(rsi_14) else None,
            "pct_from_52w_high": (price / high_52w - 1) * 100 if high_52w else None,
            "pct_from_52w_low": (price / low_52w - 1) * 100 if low_52w else None,
            "market_cap": market_cap if market_cap is not None else 0.0,
            "residual_momentum": residual_momentum,
            "sector": "Unknown",   # enriquecido en fase 2 (solo finalistas)
            "name": None,          # idem (el caller pone el ticker por defecto)
        }
    except Exception as exc:
        logger.warning("compute_screen_data error: %s", exc)
        return None


@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=5))
def _fetch_screen_data(ticker: str, period: str = "1y", bench_close=None) -> Optional[dict]:
    """
    Path yfinance: descarga el historial + market_cap y delega el calculo en
    _compute_screen_data. period="1y" para que high_52w/low_52w sean anuales.
    """
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period=period, auto_adjust=True)
        if hist is None or hist.empty or len(hist) < 22:
            return None
        # fast_info da market_cap SIN la llamada pesada de t.info.
        market_cap = 0.0
        try:
            market_cap = float(t.fast_info["market_cap"] or 0)
        except Exception:
            market_cap = 0.0
        data = _compute_screen_data(hist, market_cap, bench_close)
        if data is not None:
            data["name"] = ticker
        return data
    except Exception as exc:
        logger.warning("Screen fetch failed for %s: %s", ticker, exc)
        return None


def _check_any_of(data: dict, any_of: list[dict]) -> tuple[bool, list[str]]:
    """
    Verifica que al menos UNA condicion de momentum se cumple.
    Returns (passed, reasons). Marca reasons especiales con "[reversal]"
    para que el supervisor pueda detectar el carril de entrada.
    """
    passed: list[str] = []
    for cond in any_of:
        for key, val in cond.items():
            if key == "min_return_1mo" and data.get("return_1mo") is not None:
                if data["return_1mo"] >= val:
                    passed.append(f"ret_1mo={data['return_1mo']:.1f}%>={val}%")
            elif key == "min_return_3mo" and data.get("return_3mo") is not None:
                if data["return_3mo"] >= val:
                    passed.append(f"ret_3mo={data['return_3mo']:.1f}%>={val}%")
            elif key == "min_volume_spike" and data.get("volume_spike") is not None:
                if data["volume_spike"] >= val:
                    passed.append(f"vol_spike={data['volume_spike']:.2f}x>={val}x")
            elif key == "near_52w_high_pct" and data.get("pct_from_52w_high") is not None:
                if abs(data["pct_from_52w_high"]) <= val:
                    passed.append(f"near_52w_high (-{abs(data['pct_from_52w_high']):.1f}%)")
            elif key == "capitulation_setup" and isinstance(val, dict):
                # Compra en sangre: volume spike + RSI saliendo de oversold + cerca de min
                spike = data.get("volume_spike")
                rsi = data.get("rsi_14")
                pct_low = data.get("pct_from_52w_low")
                min_spike = val.get("min_volume_spike", 2.5)
                rsi_low = val.get("rsi_low", 25)
                rsi_high = val.get("rsi_high", 45)
                max_pct_low = val.get("max_pct_from_52w_low", 25)
                if (
                    spike is not None and rsi is not None and pct_low is not None
                    and spike >= min_spike
                    and rsi_low <= rsi <= rsi_high
                    and 0 <= pct_low <= max_pct_low
                ):
                    passed.append(
                        f"[reversal] spike={spike:.2f}x rsi={rsi:.0f} "
                        f"pct_from_low={pct_low:.1f}%"
                    )
    return bool(passed), passed


def _check_exclusions(data: dict, exclude: list[dict]) -> tuple[bool, Optional[str]]:
    """Devuelve (passed, reason_excluded)."""
    for cond in exclude:
        for key, val in cond.items():
            if key == "max_price_drop_1mo" and data.get("return_1mo") is not None:
                if data["return_1mo"] <= val:
                    return False, f"dropped {data['return_1mo']:.1f}% in 1mo"
            elif key == "max_rsi_14" and data.get("rsi_14") is not None:
                if data["rsi_14"] >= val:
                    return False, f"RSI {data['rsi_14']:.1f}>={val} (extreme overbought)"
    return True, None


def _bell(x: float, peak: float, half_width: float) -> float:
    """
    Curva en campana centrada en `peak` con anchura `half_width` (a 0).
    Devuelve 1.0 en peak, 0.0 a peak+/-half_width, lineal entre medias.
    """
    if half_width <= 0:
        return 0.0
    d = abs(x - peak) / half_width
    return max(0.0, 1.0 - d)


def _plateau(
    x: float,
    lo_zero: float,
    lo_full: float,
    hi_full: float,
    hi_zero: float,
    *,
    high_floor: float = 0.0,
) -> float:
    """
    Meseta normalizada [0.0..1.0]: 1.0 en [lo_full, hi_full], rampa lineal
    fuera de la meseta, con suelo opcional `high_floor` por la derecha para no
    castigar a 0 los breakouts fuertes (52w high / post-FDA).
    """
    if x <= lo_zero:
        return 0.0
    if x < lo_full:
        return (x - lo_zero) / max(lo_full - lo_zero, 1e-9)
    if x <= hi_full:
        return 1.0
    if x >= hi_zero:
        return high_floor
    frac = 1.0 - (x - hi_full) / max(hi_zero - hi_full, 1e-9)
    return max(high_floor, high_floor + (1.0 - high_floor) * frac)


def _momentum_score(data: dict, passed_reasons: list[str]) -> float:
    """
    Score 0-100 para ordenar candidatos. Filosofia scout (sin contradiccion con 52w-high):
      - Momentum 1m/3m con meseta: premia momentum temprano (+10..+30% 1m, +15..+45% 3m)
        pero conserva suelo parcial en ganadores fuertes (+45%..+100%) en vez de darles 0.
      - Volumen anomalo: lineal hasta 3x (cap en 30 pts).
      - Posicion 52w: meseta amplia [0.45..0.90] para premiar tanto breakouts tempranos
        como lideres en maximos de 52 semanas (George & Hwang 2004, alineado con
        `near_52w_high_pct: 15`), mas zona de capitulacion/reversal [0.05..0.20].
      - RSI: campana en 55; penaliza sobrecompra extrema > 80.
    """
    score = 0.0

    # --- 1) MOMENTUM: meseta con suelo parcial en ganadores fuertes ---
    ret_1mo = data.get("return_1mo")
    ret_3mo = data.get("return_3mo")
    mom_score = 0.0
    if ret_1mo is not None:
        mom_score += _plateau(ret_1mo, -10.0, 10.0, 30.0, 65.0, high_floor=0.35) * 22
    if ret_3mo is not None:
        mom_score += _plateau(ret_3mo, -15.0, 15.0, 45.0, 110.0, high_floor=0.35) * 18
    score += mom_score   # 0-40

    # --- 2) VOLUMEN ANOMALO ---
    vs = data.get("volume_spike") or 1.0
    if vs <= 3:
        score += max((vs - 1) / 2, 0) * 30
    else:
        score += 30.0
    if vs < 0.5:
        score -= 8

    # --- 3) POSICION 52w: meseta breakout + 52w-high (0.45..0.90) + reversal ---
    pct_high = data.get("pct_from_52w_high")  # negativo o cero
    pct_low  = data.get("pct_from_52w_low")   # positivo (% por encima del min)

    if pct_low is not None and pct_high is not None and (pct_low + abs(pct_high)) > 0:
        position = pct_low / (pct_low + abs(pct_high))   # 0 = en min, 1 = en max

        # Meseta amplia: cuerpo de tendencia Y cerca de maximos 52w (hasta -10% del max)
        breakout_zone = _plateau(position, 0.20, 0.45, 0.90, 1.02, high_floor=0.60)
        # Sweet spot 2: 0.05-0.20 (capitulacion / inicio de reversal)
        reversal_zone = _bell(position, peak=0.10, half_width=0.20)
        # Penalizacion suave solo en extremos verticales (>0.96) con RSI alto
        overext_penalty = max(position - 0.96, 0) * 75  # max ~3 pts en position=1.0

        rsi = data.get("rsi_14") or 50
        reversal_volume_bonus = (data.get("volume_spike") or 1) >= 1.5
        reversal_rsi_bonus = 30 < rsi < 50
        if not (reversal_volume_bonus or reversal_rsi_bonus):
            reversal_zone *= 0.4

        zone_score = max(breakout_zone, reversal_zone) * 30 - overext_penalty
        score += zone_score
    elif pct_high is not None:
        if pct_high >= -15:
            score += 12

    # --- 4) RSI: campana en 55 ---
    rsi = data.get("rsi_14") or 50
    # peak 55, ancho 25: rsi=55 da 5; rsi=30 o 80 da 0; rsi>80 negativo
    rsi_bonus = _bell(rsi, peak=55.0, half_width=25.0) * 5
    score += rsi_bonus
    if rsi > 80:
        score -= 5
    if rsi < 25:
        score -= 3   # capitulacion total -> ojo

    # --- 5) Bonus por consistencia: 2+ razones del any_of ---
    if len(passed_reasons) >= 2:
        score += 5

    return round(max(0.0, min(score, 100)), 1)


# ------------------------------------------------------------
# Predicados de carril (puros) + runner de carriles de senal
# ------------------------------------------------------------
def _residual_qualifies(data: dict, lane_cfg: dict) -> Optional[str]:
    """Carril residual-momentum: fuerza idiosincratica >= umbral."""
    rm = data.get("residual_momentum")
    if rm is None:
        return None
    min_pct = lane_cfg.get("min_pct", 10.0)
    return f"residual_mom={rm:.1f}%>={min_pct}%" if rm >= min_pct else None


def _is_squeeze_setup(si: Optional[dict], lane_cfg: dict) -> Optional[str]:
    """
    Carril squeeze: days-to-cover alto Y short interest SUBIENDO.
    Descarta artefactos de FINRA donde averageDailyVolumeQuantity == 0
    (FINRA devuelve daysToCoverQuantity = 999.99 para acciones iliquidas/halted).
    """
    if not si:
        return None
    dtc = si.get("short_ratio")
    chg = si.get("change_pct")
    adv = si.get("avg_daily_volume")
    if dtc is None or chg is None:
        return None
    if adv is not None and float(adv) <= 0:
        return None
    if float(dtc) >= 100.0:
        return None
    if dtc >= lane_cfg.get("min_days_to_cover", 5.0) and chg >= lane_cfg.get("min_si_change_pct", 5.0):
        return f"squeeze dtc={dtc:.1f}d SI+{chg:.0f}%"
    return None


def _is_cluster_buy(ins: Optional[dict], lane_cfg: dict) -> Optional[str]:
    """
    Carril insider-cluster: varias COMPRAS Form 4 (codigo P) de conviccion.
    n_buys cuenta transacciones de compra (proxy de "varios insiders").
    """
    if not ins:
        return None
    n_buys = ins.get("n_buys", 0)
    value = ins.get("value_usd", 0.0) or 0.0
    net = ins.get("net_shares", 0)
    if (n_buys >= lane_cfg.get("min_buyers", 2)
            and value >= lane_cfg.get("min_value_usd", 100_000)
            and net > 0):
        return f"insider_cluster n_buys={n_buys} ${value/1e3:.0f}k"
    return None


def _sue_qualifies(sue: Optional[float], lane_cfg: dict) -> Optional[str]:
    """Carril SUE/PEAD: sorpresa de beneficios estandarizada >= umbral."""
    if sue is None:
        return None
    min_sue = lane_cfg.get("min_sue", 1.5)
    return f"SUE={sue:.1f}>={min_sue}" if sue >= min_sue else None


def _signal_lane_bonus(reasons: list[str]) -> float:
    """
    Bonus al score para que los nombres descubiertos por carriles de senal
    (ortogonales al momentum) COMPITAN por las plazas de max_candidates en vez
    de quedar sepultados por su (bajo) momentum_score basado en precio.
    """
    bonus = 0.0
    for r in reasons:
        if r.startswith("insider_cluster"):
            bonus += 22
        elif r.startswith("squeeze"):
            bonus += 16
        elif r.startswith("SUE"):
            bonus += 14
        elif r.startswith("residual_mom"):
            bonus += 12
    return min(bonus, 40.0)


def _run_signal_lanes(
    pool: list[str],
    lanes_cfg: dict,
    max_workers: int = 12,
    *,
    return_payloads: bool = False,
):
    """
    Ejecuta los carriles de senal (squeeze/insider/SUE) sobre el pool de
    'near-miss' (paso filtros duros pero no momentum/residual).
    Rota el orden del pool con semilla de la fecha del dia para que los tickers
    dinamicos de EDGAR reciban la misma cobertura que los primeros del universo
    estatico. Si `return_payloads=True`, devuelve `(rescued_reasons, payloads)`
    para reutilizar FINRA/Form4/SUE sin volver a descargarlos.
    """
    import random
    from datetime import date

    rescued: dict[str, list[str]] = {}
    payloads: dict[str, dict] = {}
    if not pool:
        return (rescued, payloads) if return_payloads else rescued

    # Rotacion determinista diaria: evita escanear siempre los mismos 40 estaticos.
    rotated = list(pool)
    random.Random(f"lanes-{date.today().isoformat()}").shuffle(rotated)

    def _add(ticker: str, reason: Optional[str], key: str, raw_payload) -> None:
        if reason:
            rescued.setdefault(ticker, []).append(reason)
            if raw_payload is not None:
                payloads.setdefault(ticker, {})[key] = raw_payload

    def _scan(subset, fetch, predicate, cfg, payload_key: str) -> None:
        with ThreadPoolExecutor(max_workers=max_workers) as pool_ex:
            futs = {pool_ex.submit(fetch, t): t for t in subset}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    payload = fut.result()
                except Exception:
                    payload = None
                _add(t, predicate(payload, cfg), payload_key, payload)

    sq = lanes_cfg.get("squeeze", {}) or {}
    if sq.get("enabled"):
        from collectors.finra_collector import fetch_short_interest
        _scan(
            rotated[: int(sq.get("max_tickers", 120))],
            fetch_short_interest, _is_squeeze_setup, sq, "short_interest",
        )

    ins_cfg = lanes_cfg.get("insider_cluster", {}) or {}
    if ins_cfg.get("enabled"):
        from collectors.sec_collector import fetch_sec_insider, sec_available
        if sec_available():
            look = int(ins_cfg.get("lookback_days", 90))
            _scan(
                rotated[: int(ins_cfg.get("max_tickers", 40))],
                lambda t: fetch_sec_insider(t, look),
                _is_cluster_buy, ins_cfg, "insider_transactions",
            )

    sue_cfg = lanes_cfg.get("sue", {}) or {}
    if sue_cfg.get("enabled"):
        from collectors.sec_collector import fetch_sec_quarterly_sue, sec_available
        if sec_available():
            _scan(
                rotated[: int(sue_cfg.get("max_tickers", 80))],
                fetch_sec_quarterly_sue, _sue_qualifies, sue_cfg, "sue_score",
            )

    return (rescued, payloads) if return_payloads else rescued


def screen_stocks(
    universe: list[str],
    cfg: dict,
    max_workers: int = 12,
    *,
    enrich_meta: bool = True,
) -> list[StockCandidate]:
    """
    Aplica los filtros del watchlist.yaml -> stock_screener al universo.
    Devuelve los candidatos ordenados por momentum_score descendente.
    `enrich_meta=False` evita la llamada duplicada a `yf.Ticker().info` cuando
    el pipeline va a ejecutar `fetch_stock_data` acto seguido.
    """
    if not universe:
        return []

    min_mc = cfg.get("min_market_cap", 0)
    max_mc = cfg.get("max_market_cap", float("inf"))
    min_vol = cfg.get("min_avg_volume", 0)
    min_dollar_vol = cfg.get("min_avg_dollar_volume", 0)
    min_price = cfg.get("min_price", 0)
    any_of = cfg.get("any_of", [])
    exclude = cfg.get("exclude", [])
    max_candidates = cfg.get("max_candidates", 25)

    lanes_cfg = cfg.get("discovery_lanes", {}) or {}
    residual_cfg = lanes_cfg.get("residual_momentum", {}) or {}

    # Fuente de velas: "polygon" lee del cache local (sin limite de yfinance,
    # cubre todo el universo) o "yfinance" (fetch por ticker, tope ~200 por el
    # rate-limit). Default yfinance para no romper si Polygon no esta configurado.
    data_source = str(cfg.get("data_source", "yfinance")).lower()
    bench_ticker = residual_cfg.get("benchmark", "SPY")

    logger.info(
        "Screening %d tickers (source=%s, workers=%d)...",
        len(universe), data_source, max_workers,
    )

    results: dict[str, dict] = {}
    # require_market_cap: con Polygon el grouped-daily no trae market cap, asi que
    # el filtro de tamano se difiere a los finalistas (ver collect_data_node).
    require_market_cap = bool(cfg.get("require_market_cap", True))

    if data_source == "polygon":
        from collectors.polygon_collector import bars_dataframe
        bench_close = None
        if residual_cfg.get("enabled"):
            bdf = bars_dataframe(bench_ticker)
            bench_close = bdf["Close"] if bdf is not None else None
        for t in universe:
            t = str(t).upper()   # defensa: YAML puede colar bools (ON/NO/YES...)
            hdf = bars_dataframe(t)
            data = _compute_screen_data(hdf, None, bench_close)
            if data:
                data["name"] = t
                results[t] = data
        require_market_cap = False   # sin market cap en el store -> diferido
    else:
        # Benchmark para momentum residual: una sola descarga compartida.
        bench_close = None
        if residual_cfg.get("enabled"):
            try:
                bh = yf.Ticker(bench_ticker).history(period="1y", auto_adjust=True)
                if bh is not None and not bh.empty:
                    bench_close = bh["Close"]
            except Exception as exc:
                logger.warning("Benchmark %s fetch for residual momentum failed: %s", bench_ticker, exc)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_fetch_screen_data, t, "1y", bench_close): t for t in universe}
            for fut in as_completed(futures):
                t = futures[fut]
                data = fut.result()
                if data:
                    results[t] = data

    logger.info("Fetched data for %d/%d tickers", len(results), len(universe))

    def _passes_hard_filters(data: dict) -> bool:
        # Filtros duros comunes a TODOS los carriles (liquidez/tamano/precio).
        mc = data.get("market_cap") or 0
        if mc <= 0:
            if require_market_cap:
                return False
        elif mc < min_mc or mc > max_mc:
            return False
        if data["avg_volume"] < min_vol:
            return False
        if min_dollar_vol and (data.get("avg_dollar_volume") or 0) < min_dollar_vol:
            return False
        if data["price"] < min_price:
            return False
        return True

    # --- Fase 1: carriles BARATOS basados en precio (momentum + residual) ---
    # reasons_map: ticker -> razones de descubrimiento (UNION de carriles).
    # near_miss: paso filtros duros pero NINGUN carril de precio -> candidato a
    #            ser rescatado por los carriles de senal (fase 2).
    reasons_map: dict[str, list[str]] = {}
    near_miss: list[str] = []
    eligible: dict[str, dict] = {}
    for ticker, data in results.items():
        if not _passes_hard_filters(data):
            continue
        eligible[ticker] = data
        reasons: list[str] = []

        # Carril momentum (any_of) + sus exclusiones (intactas).
        ok_any, why_passed = _check_any_of(data, any_of)
        if ok_any:
            # Si entro por carril reversal/capitulation, NO aplicar
            # max_price_drop_1mo (el setup ES "cayo mucho recientemente").
            is_reversal_lane = any("[reversal]" in r for r in why_passed)
            eff_exclude = (
                [e for e in exclude if "max_price_drop_1mo" not in e]
                if is_reversal_lane else exclude
            )
            ok_excl, reason = _check_exclusions(data, eff_exclude)
            if ok_excl:
                reasons.extend(why_passed)
            else:
                logger.debug("Excluded %s: %s", ticker, reason)

        # Carril residual-momentum (UNION): fuerza idiosincratica, ortogonal
        # al momentum bruto, pero sujeto a las exclusiones duras (no cazar
        # cuchillos cayendo > -35% en 1 mes ni sobrecompra extrema RSI >= 85).
        if residual_cfg.get("enabled"):
            r = _residual_qualifies(data, residual_cfg)
            if r:
                ok_excl_res, excl_reason = _check_exclusions(data, exclude)
                if ok_excl_res:
                    reasons.append(r)
                else:
                    logger.debug("Excluded %s from residual_momentum: %s", ticker, excl_reason)

        if reasons:
            reasons_map[ticker] = reasons
        else:
            near_miss.append(ticker)

    # --- Fase 2: carriles de SENAL (squeeze/insider/SUE) sobre near-miss ---
    # Rescatan nombres ortogonales al momentum y conservan el payload ya descargado.
    rescued, lane_payloads = _run_signal_lanes(
        near_miss, lanes_cfg, max_workers=max_workers, return_payloads=True,
    )
    for ticker, extra in rescued.items():
        reasons_map.setdefault(ticker, []).extend(extra)

    # --- Construir candidatos (UNION de todos los carriles) ---
    candidates: list[StockCandidate] = []
    for ticker, reasons in reasons_map.items():
        data = eligible[ticker]
        score = min(_momentum_score(data, reasons) + _signal_lane_bonus(reasons), 100.0)
        # R1: solo carriles fundamentales ortogonales (insider_cluster, squeeze, SUE)
        # reciben reserva de cupo en el embudo; residual_momentum es precio puro y
        # compite por pre_score normal para no desplazar mejores setups tecnicos.
        is_signal_lane = ticker in rescued or any(
            r.startswith(("insider_cluster", "squeeze", "SUE"))
            for r in reasons
        )
        candidates.append(StockCandidate(
            ticker=ticker,
            name=data["name"],
            market_cap=data.get("market_cap") or 0,
            price=data["price"],
            avg_volume=data["avg_volume"],
            volume_today=data.get("volume_today"),
            return_1mo=data.get("return_1mo"),
            return_3mo=data.get("return_3mo"),
            volume_spike=data.get("volume_spike"),
            rsi_14=data.get("rsi_14"),
            pct_from_52w_high=data.get("pct_from_52w_high"),
            pct_from_52w_low=data.get("pct_from_52w_low"),
            sector=data["sector"],
            why_passed=reasons,
            momentum_score=round(score, 1),
            residual_momentum=data.get("residual_momentum"),
            avg_dollar_volume=data.get("avg_dollar_volume"),
            from_signal_lane=is_signal_lane,
            signal_payload=lane_payloads.get(ticker, {}),
        ))

    # Ordenar por momentum_score y limitar
    candidates.sort(key=lambda c: c.momentum_score, reverse=True)
    final = candidates[:max_candidates]

    # Enriquecimiento de name/sector SOLO cuando se solicita (ej. CLI `screen`);
    # el pipeline lo omite porque `fetch_stock_data` descarga `info` acto seguido.
    if enrich_meta and final:
        def _enrich_meta(c: StockCandidate) -> None:
            try:
                info = yf.Ticker(c.ticker).info or {}
                c.name = info.get("longName") or info.get("shortName") or c.ticker
                c.sector = info.get("sector") or "Unknown"
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=min(max_workers, len(final))) as pool:
            list(pool.map(_enrich_meta, final))

    logger.info(
        "Screening result: %d candidates passed filters, top %d selected",
        len(candidates), len(final),
    )
    return final

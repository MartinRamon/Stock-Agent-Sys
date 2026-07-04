"""
Indicadores tecnicos con pandas-ta (Python puro, sin LLM).

Filosofia: los LLM solo INTERPRETAN; nunca calculan.

Para SMALL-CAP SCOUT se incluyen indicadores adicionales:
  - beta_vs_spy: cuanto se mueve el activo vs el mercado (queremos beta alto)
  - corr_vs_spy: correlacion (queremos baja: descorrelacionado = alpha real)
  - bollinger_squeeze: detector de compresion de volatilidad (preludio de breakouts)
  - days_since_52w_high / _low: contexto de posicion en el ciclo
  - atr_ratio: ATR/price = volatilidad normalizada
  - volume_z_score: cuantas desviaciones estandar por encima de la media

Recibe OHLCV del activo y opcionalmente OHLCV del benchmark (SPY) para
calcular beta y correlacion.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import pandas as pd
import pandas_ta as ta

logger = logging.getLogger(__name__)


def _safe_round(value: Any, ndigits: int = 2) -> Optional[float]:
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, ndigits)
    except (TypeError, ValueError):
        return None


def _safe_bool(value: Any) -> bool:
    try:
        return bool(value)
    except Exception:
        return False


def _find_col(df: pd.DataFrame, prefix: str) -> Optional[str]:
    """
    Primera columna cuyo nombre empieza por `prefix`.

    pandas-ta 0.4.x renombro las columnas de Bollinger anadiendo el segundo
    parametro std al nombre (BBU_20_2.0 -> BBU_20_2.0_2.0). El lookup literal
    devolvia None/"unknown" EN SILENCIO: bb_position, bb_pct y sobre todo el
    detector de bollinger_squeeze (la senal que el prompt tecnico puntua 8-10)
    quedaban muertos. El prefijo tolera ambas versiones.
    """
    for c in df.columns:
        if isinstance(c, str) and c.startswith(prefix):
            return c
    return None


def _check_ema_alignment(price: float, ema20: float, ema50: float, ema200: float) -> str:
    if 0 in (ema20, ema50, ema200):
        return "unknown"
    if price > ema20 > ema50 > ema200:
        return "perfectly_bullish"
    if price < ema20 < ema50 < ema200:
        return "perfectly_bearish"
    if price > ema50 > ema200:
        return "bullish"
    if price < ema50 < ema200:
        return "bearish"
    return "mixed"


def _detect_rsi_divergence(df: pd.DataFrame, window: int = 14) -> str:
    """
    Divergencia simplificada: compara la direccion del precio vs RSI en las
    ultimas `window` velas. Si precio sube pero RSI baja => bearish_divergence,
    y viceversa.
    """
    if "RSI_14" not in df.columns or len(df) < window + 1:
        return "none"
    try:
        recent = df.iloc[-window:]
        price_trend = recent["Close"].iloc[-1] - recent["Close"].iloc[0]
        rsi_trend = recent["RSI_14"].iloc[-1] - recent["RSI_14"].iloc[0]
        if price_trend > 0 and rsi_trend < -5:
            return "bearish_divergence"
        if price_trend < 0 and rsi_trend > 5:
            return "bullish_divergence"
        return "none"
    except Exception:
        return "none"


def _sharpe_3m(returns_series: pd.Series, risk_free_daily: float = 0.0) -> Optional[float]:
    try:
        daily_returns = returns_series.pct_change().dropna()
        if len(daily_returns) < 20:
            return None
        excess = daily_returns - risk_free_daily
        std = excess.std()
        if std == 0 or pd.isna(std):
            return None
        # Anualizado (~252 dias bursatiles)
        return _safe_round((excess.mean() / std) * math.sqrt(252), 2)
    except Exception:
        return None


def _max_drawdown(close: pd.Series) -> Optional[float]:
    try:
        roll_max = close.cummax()
        drawdown = (close - roll_max) / roll_max
        return _safe_round(drawdown.min() * 100, 2)  # %
    except Exception:
        return None


def _bollinger_squeeze(df: pd.DataFrame) -> str:
    """
    Detector de squeeze: cuando las Bollinger Bands se estrechan en relacion
    al Keltner Channel, es preludio de breakout. Indicador simplificado:
    si el ancho de BB esta en el 20% mas bajo de los ultimos 60 dias = squeeze.
    """
    try:
        upper_col = _find_col(df, "BBU_20")
        lower_col = _find_col(df, "BBL_20")
        if upper_col is None or lower_col is None or len(df) < 60:
            return "unknown"
        bb_width = df[upper_col] - df[lower_col]
        recent_widths = bb_width.tail(60).dropna()
        if recent_widths.empty:
            return "unknown"
        current_width = bb_width.iloc[-1]
        q20 = recent_widths.quantile(0.20)
        q80 = recent_widths.quantile(0.80)
        if current_width <= q20:
            return "squeeze_active"   # compresion: breakout inminente
        if current_width >= q80:
            return "expansion"         # ya expandido, late
        return "neutral"
    except Exception:
        return "unknown"


def _naive_daily_index(s: pd.Series) -> pd.Series:
    """
    Normaliza el indice a fecha naive (sin tz, sin hora) para alinear activos
    de mercados con husos distintos. Sin esto, el inner join de una accion
    europea (cierre 17:30 Europe/Amsterdam) contra IWM/SPY (16:00
    America/New_York) comparaba instantes UTC distintos -> interseccion vacia
    -> beta/corr quedaban None EN SILENCIO para todo el universo europeo.
    """
    if isinstance(s.index, pd.DatetimeIndex):
        idx = s.index
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s = pd.Series(s.to_numpy(), index=idx.normalize())
    return s


def _beta_and_corr(stock_close: pd.Series, bench_close: pd.Series) -> tuple[Optional[float], Optional[float]]:
    """Calcula beta y correlacion del activo vs el benchmark (returns diarios)."""
    try:
        # Alinea por fecha (naive, ver _naive_daily_index)
        stock_close = _naive_daily_index(stock_close)
        bench_close = _naive_daily_index(bench_close)
        df_align = pd.concat([stock_close, bench_close], axis=1, join="inner").dropna()
        if len(df_align) < 30:
            return None, None
        df_align.columns = ["s", "b"]
        rs = df_align["s"].pct_change().dropna()
        rb = df_align["b"].pct_change().dropna()
        # Alinea series
        common = rs.index.intersection(rb.index)
        rs, rb = rs.loc[common], rb.loc[common]
        if len(rs) < 30:
            return None, None
        cov = float(((rs - rs.mean()) * (rb - rb.mean())).sum() / (len(rs) - 1))
        var_b = float(rb.var())
        beta = cov / var_b if var_b > 0 else None
        corr = float(rs.corr(rb))
        return (
            _safe_round(beta, 2) if beta is not None else None,
            _safe_round(corr, 2),
        )
    except Exception:
        return None, None


def _days_since_extreme(df: pd.DataFrame, kind: str = "high") -> Optional[int]:
    """Dias desde el maximo (kind='high') o minimo ('low') del periodo."""
    try:
        if kind == "high":
            idx = df["High"].idxmax()
        else:
            idx = df["Low"].idxmin()
        return int((df.index[-1] - idx).days)
    except Exception:
        return None


def _volume_z_score(df: pd.DataFrame, lookback: int = 20) -> Optional[float]:
    """Z-score del volumen actual vs media de `lookback` dias."""
    try:
        if "Volume" not in df.columns or df["Volume"].sum() == 0:
            return None
        recent = df["Volume"].tail(lookback + 1)
        # lookback+1: las primeras `lookback` velas forman la media/std y la
        # ultima es la observacion actual (el < lookback anterior permitia
        # calcular el z-score con una vela de menos).
        if len(recent) < lookback + 1:
            return None
        mean = recent.iloc[:-1].mean()
        std = recent.iloc[:-1].std()
        if std == 0 or pd.isna(std):
            return None
        return _safe_round((recent.iloc[-1] - mean) / std, 2)
    except Exception:
        return None


def calculate_indicators(
    df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
    benchmark_label: str = "spy",
) -> Optional[dict]:
    """
    Recibe DataFrame OHLCV y devuelve dict con todos los indicadores
    listos para pasar al LLM.

    Si se pasa `benchmark_df` (OHLCV del benchmark), calcula beta, correlacion
    y fuerza relativa. `benchmark_label` nombra las claves de salida:
      - stocks: "spy"  -> beta_vs_spy / corr_vs_spy / rel_strength_vs_spy_pct
      - crypto: "btc"  -> beta_vs_btc / corr_vs_btc / rel_strength_vs_btc_pct
        (F3/A1: en crypto la fuerza relativa vs BTC es EL factor numero uno).
    """
    if df is None or len(df) < 30:
        return None

    df = df.copy()
    # Normalizar nombres de columna (yfinance ya usa Title Case)
    df.columns = [c.title() if isinstance(c, str) else c for c in df.columns]

    try:
        # === MOMENTUM ===
        df.ta.rsi(length=14, append=True)
        df.ta.rsi(length=7, append=True)
        df.ta.stoch(append=True)

        # === TENDENCIA ===
        df.ta.macd(append=True)
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=50, append=True)
        df.ta.ema(length=200, append=True)
        df.ta.adx(length=14, append=True)

        # === VOLATILIDAD ===
        df.ta.bbands(length=20, append=True)
        df.ta.atr(length=14, append=True)

        # === VOLUMEN ===
        if "Volume" in df.columns and df["Volume"].sum() > 0:
            df.ta.obv(append=True)
            df.ta.vwap(append=True)

        last = df.iloc[-1]
        prev5 = df.iloc[-5] if len(df) >= 5 else df.iloc[0]
        price = float(last["Close"])

        # Retornos
        returns = {
            "1d":  _safe_round(((price / df["Close"].iloc[-2])  - 1) * 100, 2) if len(df) >= 2 else None,
            "5d":  _safe_round(((price / df["Close"].iloc[-5])  - 1) * 100, 2) if len(df) >= 5 else None,
            "1mo": _safe_round(((price / df["Close"].iloc[-21]) - 1) * 100, 2) if len(df) >= 21 else None,
            "3mo": _safe_round(((price / df["Close"].iloc[-63]) - 1) * 100, 2) if len(df) >= 63 else None,
        }

        # Bollinger Bands (lookup por prefijo: ver _find_col)
        bb_upper_col = _find_col(df, "BBU_20")
        bb_lower_col = _find_col(df, "BBL_20")
        bb_upper = last.get(bb_upper_col) if bb_upper_col else None
        bb_lower = last.get(bb_lower_col) if bb_lower_col else None
        if bb_upper and bb_lower and not pd.isna(bb_upper) and not pd.isna(bb_lower):
            bb_position = (
                "overbought" if price > bb_upper
                else "oversold" if price < bb_lower
                else "neutral"
            )
            bb_pct = _safe_round((price - bb_lower) / (bb_upper - bb_lower) * 100, 1)
        else:
            bb_position, bb_pct = "unknown", None

        # MACD
        macd_hist = last.get("MACDh_12_26_9")
        macd_prev = prev5.get("MACDh_12_26_9")
        if pd.notna(macd_hist) and pd.notna(macd_prev):
            macd_signal = (
                "bullish_crossover" if macd_hist > 0 and macd_prev <= 0
                else "bearish_crossover" if macd_hist < 0 and macd_prev >= 0
                else "bullish" if macd_hist > 0
                else "bearish"
            )
        else:
            macd_signal = "unknown"

        rsi_14 = _safe_round(last.get("RSI_14"), 2) or 0.0
        ema20 = float(last.get("EMA_20") or 0)
        ema50 = float(last.get("EMA_50") or 0)
        ema200 = float(last.get("EMA_200") or 0)
        adx_14 = _safe_round(last.get("ADX_14"), 2) or 0.0

        volume_vs_avg = None
        if "Volume" in df.columns:
            vol_ma20 = df["Volume"].rolling(20).mean().iloc[-1]
            if pd.notna(vol_ma20) and vol_ma20 > 0:
                volume_vs_avg = _safe_round(last["Volume"] / vol_ma20, 2)

        # === SMALL-CAP SCOUT extras ===
        squeeze = _bollinger_squeeze(df)
        days_high = _days_since_extreme(df, "high")
        days_low = _days_since_extreme(df, "low")
        atr_value = _safe_round(last.get("ATRr_14"), 4)
        atr_ratio = _safe_round((atr_value / price) * 100, 2) if atr_value and price else None
        vol_z = _volume_z_score(df)

        beta_vs_bench = None
        corr_vs_bench = None
        rel_strength = None
        if benchmark_df is not None and not benchmark_df.empty:
            beta_vs_bench, corr_vs_bench = _beta_and_corr(df["Close"], benchmark_df["Close"])
            # Fuerza relativa: outperformance del activo vs el benchmark en la
            # misma ventana de ~63 sesiones que returns["3mo"] (puntos porcentuales).
            # Positivo = bate al benchmark. Ambos lados deben medir la MISMA ventana.
            try:
                bench_close = benchmark_df["Close"].dropna()
                if len(bench_close) >= 63 and returns["3mo"] is not None:
                    bench_start = bench_close.iloc[-63]
                    if bench_start > 0:
                        bench_ret = (bench_close.iloc[-1] / bench_start - 1) * 100
                        rel_strength = _safe_round(returns["3mo"] - bench_ret, 2)
            except Exception:
                rel_strength = None

        # Posicion en el rango 52w (0=min, 100=max)
        period_low = float(df["Low"].min())
        period_high = float(df["High"].max())
        pct_range_position = _safe_round(
            (price - period_low) / (period_high - period_low) * 100, 1
        ) if period_high > period_low else None

        return {
            "price": _safe_round(price, 4),
            "returns": returns,

            # Momentum
            "rsi_14": rsi_14,
            "rsi_7":  _safe_round(last.get("RSI_7"), 2),
            "rsi_signal": (
                "overbought" if rsi_14 > 70
                else "oversold" if rsi_14 < 30
                else "neutral"
            ),
            "stoch_k": _safe_round(last.get("STOCHk_14_3_3"), 2),
            "stoch_d": _safe_round(last.get("STOCHd_14_3_3"), 2),
            "rsi_divergence": _detect_rsi_divergence(df),

            # Tendencia
            "macd_signal":    macd_signal,
            "adx":            adx_14,
            "trend_strength": "strong" if adx_14 > 25 else "moderate" if adx_14 > 15 else "weak",
            "above_ema20":    _safe_bool(price > ema20) if ema20 else None,
            "above_ema50":    _safe_bool(price > ema50) if ema50 else None,
            "above_ema200":   _safe_bool(price > ema200) if ema200 else None,
            "ema_alignment":  _check_ema_alignment(price, ema20, ema50, ema200),

            # Volatilidad
            "bb_position": bb_position,
            "bb_pct":      bb_pct,
            "atr_14":      _safe_round(last.get("ATRr_14"), 4),

            # Volumen
            "volume_vs_avg":     volume_vs_avg,
            "volume_z_score":    vol_z,

            # Riesgo / rendimiento (ventana ~3 meses = ultimas 63 sesiones)
            "sharpe_3m":         _sharpe_3m(df["Close"].tail(63)),
            "max_drawdown_3m":   _max_drawdown(df["Close"].tail(63)),

            # ── SMALL-CAP SCOUT extras ─────────────────────
            "atr_pct_of_price":  atr_ratio,        # volatilidad normalizada
            "bollinger_squeeze": squeeze,          # squeeze_active = breakout pending
            "days_since_high":   days_high,        # dias desde max del periodo
            "days_since_low":    days_low,         # dias desde min (mas alto = recuperacion)
            "range_position_pct": pct_range_position,
            f"beta_vs_{benchmark_label}": beta_vs_bench,   # >1.5 = se mueve mas que el benchmark
            f"corr_vs_{benchmark_label}": corr_vs_bench,   # baja = descorrelacionado (alpha)
            f"rel_strength_vs_{benchmark_label}_pct": rel_strength,  # outperformance pp
        }

    except Exception as exc:
        logger.error("Indicator calculation error: %s", exc, exc_info=True)
        return None


def crypto_ohlcv_to_dataframe(ohlcv_data) -> pd.DataFrame:
    """
    Convierte la respuesta de CoinGecko a DataFrame OHLCV diario.

    Acepta dos formatos:
      A) lista [[ts, O, H, L, C], ...]  -> /coins/{id}/ohlc (SIN volumen)
      B) dict {prices, total_volumes}    -> /coins/{id}/market_chart (CON volumen)

    Cuando recibe formato B, agrega los puntos por dia (resample 'D') para
    obtener O/H/L/C diarios + volumen sumado.
    """
    if not ohlcv_data:
        return pd.DataFrame()

    # ---- Formato B: market_chart (con volumen) ----
    if isinstance(ohlcv_data, dict):
        prices = ohlcv_data.get("prices") or []
        volumes = ohlcv_data.get("total_volumes") or []
        if not prices:
            return pd.DataFrame()

        df_p = pd.DataFrame(prices, columns=["timestamp", "price"])
        df_v = pd.DataFrame(volumes, columns=["timestamp", "volume"]) if volumes \
            else pd.DataFrame(columns=["timestamp", "volume"])
        df_p["timestamp"] = pd.to_datetime(df_p["timestamp"], unit="ms")
        df_v["timestamp"] = pd.to_datetime(df_v["timestamp"], unit="ms") if not df_v.empty \
            else df_v.get("timestamp")

        df_p = df_p.set_index("timestamp").sort_index()
        if not df_v.empty:
            df_v = df_v.set_index("timestamp").sort_index()

        # Agrega a diario: O/H/L/C de price + volumen sumado
        ohlc = df_p["price"].resample("1D").ohlc()
        ohlc.columns = ["Open", "High", "Low", "Close"]
        if not df_v.empty:
            vol = df_v["volume"].resample("1D").sum()
            ohlc["Volume"] = vol
        else:
            ohlc["Volume"] = 0
        return ohlc.dropna(subset=["Close"])

    # ---- Formato A: /ohlc legacy (sin volumen) ----
    if isinstance(ohlcv_data, list):
        df = pd.DataFrame(ohlcv_data, columns=["timestamp", "Open", "High", "Low", "Close"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df["Volume"] = 0
        return df

    return pd.DataFrame()

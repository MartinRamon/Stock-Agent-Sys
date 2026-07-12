"""
Seguimiento de picks entre runs (produccion 2026-07) -- Python puro, sin LLM.

Un pick que reaparece en runs consecutivas NO es ruido: es la tesis
fortaleciendose (o debilitandose). Pero para quien ya compro con la senal
original, re-presentarlo como "nueva idea" confunde y puede inducir a duplicar
posicion. Este modulo ETIQUETA en vez de suprimir:

  - Los picks de hoy cuyo ticker ya fue top pick en los ultimos lookback_days
    se marcan como SEGUIMIENTO (pick['_followup']) con la evolucion del
    composite y una guia operativa (mantener / valorar anadir / vigilar salida).
  - Los picks previos que HOY no estan en el top se listan aparte con su estado
    actual: esa es la senal de mantenimiento/salida que una supresion ciega
    ocultaria (si el score se hundio, es aviso de vender lo que ya tienes).

Umbrales de la guia (sobre el delta de composite 0-10):
  >= +0.5  la tesis se fortalece      <= -1.0  la tesis se debilita
  entre medias: tesis intacta.
"""
from __future__ import annotations

from typing import Optional


def classify_repeats(picks: list[dict], recent_map: dict) -> int:
    """
    Anota in place pick['_followup'] en los picks cuyo ticker ya fue top pick
    reciente. `recent_map`: {TICKER_UPPER: {ticker, picked_at, composite_score}}
    (salida de storage.db.get_recent_top_picks). Devuelve el numero de repeats.
    """
    n = 0
    for p in picks:
        tk = str(p.get("ticker", "")).upper()
        prev = recent_map.get(tk)
        if not prev:
            continue
        delta: Optional[float] = None
        try:
            delta = round(
                float(p.get("composite_score")) - float(prev["composite_score"]), 1
            )
        except (TypeError, ValueError):
            delta = None
        if delta is None:
            guidance = "sin comparacion de score posible; mantener plan original"
        elif delta >= 0.5:
            guidance = ("la tesis se FORTALECE (valorar anadir solo si no supera "
                        "tu riesgo por idea)")
        elif delta <= -1.0:
            guidance = "la tesis se DEBILITA (vigilar salida / ajustar stop)"
        else:
            guidance = "tesis intacta (mantener plan original, no duplicar compra)"
        p["_followup"] = {
            "prev_date": prev.get("picked_at"),
            "prev_composite": prev.get("composite_score"),
            "delta": delta,
            "guidance": guidance,
        }
        n += 1
    return n


def build_followup_watch(
    recent_map: dict,
    current_tickers: list,
    analyses: list[dict],
) -> list[dict]:
    """
    Picks recientes que HOY no estan en el top: estado actual de cada uno.
    Es la senal de mantenimiento/salida para posiciones ya abiertas.

      - Si el ticker fue analizado hoy: composite/recomendacion actuales;
        composite < 5 o recomendacion sell => senal de SALIDA.
      - Si ni siquiera paso el screener: el momentum se apago; se mantiene el
        plan original (stop/target del dia del pick siguen vigentes).
    """
    current = {str(t).upper() for t in current_tickers if t}
    by_ticker = {
        str(a.get("ticker", "")).upper(): a for a in analyses if isinstance(a, dict)
    }
    out: list[dict] = []
    for tk, prev in recent_map.items():
        if tk in current:
            continue
        a = by_ticker.get(tk)
        comp = rec = None
        if a is None:
            status = "no paso el screener hoy (momentum apagado)"
            guidance = "mantener plan original (stop/target del dia del pick)"
        else:
            comp = a.get("composite_score")
            rec = a.get("recommendation")
            try:
                c = float(comp)
            except (TypeError, ValueError):
                c = None
            status = f"analizado hoy: composite {comp}, {rec}"
            if rec in ("sell", "strong_sell") or (c is not None and c < 5.0):
                guidance = "senal de SALIDA: la tesis ya no se sostiene"
            else:
                guidance = "sin senal nueva fuerte; mantener plan original"
        out.append({
            "ticker": prev.get("ticker", tk),
            "prev_date": prev.get("picked_at"),
            "prev_composite": prev.get("composite_score"),
            "today_composite": comp,
            "today_recommendation": rec,
            "status": status,
            "guidance": guidance,
        })
    out.sort(key=lambda x: str(x["ticker"]).upper())
    return out

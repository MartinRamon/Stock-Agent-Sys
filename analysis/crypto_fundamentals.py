"""
Scorer fundamental de crypto (A3 + A5) -- Python puro, sin LLM.

Reemplaza la antigua constante `fund_score = 5` (sin senal) por un score real
de TOKENOMICS, derivado de datos gratuitos:

  A5  TVL momentum (DefiLlama)          -> uso real del protocolo creciendo/cayendo.
      mcap/TVL ratio                    -> valoracion vs uso (barato/caro).
  A3  Presion de dilucion (CoinGecko)   -> ratio supply circulante/total como
      PROXY del riesgo de unlock/vesting (el calendario exacto de DefiLlama es
      pro-only $300/mo; este proxy es $0 y va en la direccion correcta).

Filosofia scout: premia uso creciente + supply ya diluido (poco overhang);
penaliza protocolos caros vs su TVL y monedas con gran supply aun bloqueado.
"""
from __future__ import annotations

from typing import Optional


def _circulating_ratio(coin: dict) -> Optional[float]:
    """circulante / (max_supply o total_supply). None si no hay datos."""
    circ = coin.get("circulating_supply")
    denom = coin.get("max_supply") or coin.get("total_supply")
    try:
        circ = float(circ)
        denom = float(denom)
    except (TypeError, ValueError):
        return None
    if denom <= 0 or circ <= 0:
        return None
    return min(circ / denom, 1.0)  # cap 1.0 (algunos reportan circ>total por ruido)


def score_crypto_fundamentals(coin: dict, tvl_signal: dict) -> dict:
    """
    Devuelve un analisis fundamental crypto con la MISMA forma que usan los
    otros agentes (score 0-10 + confidence), pero calculado de forma
    determinista (sin LLM).
    """
    score = 5.0
    points: list[str] = []

    # ---- A3: presion de dilucion (proxy de unlocks via supply ratio) ----
    circ_ratio = _circulating_ratio(coin)
    if circ_ratio is None:
        dilution_risk = "unknown"
    elif circ_ratio >= 0.85:
        score += 1.0
        dilution_risk = "low"
        points.append(f"supply {circ_ratio:.0%} circulante (poco overhang de unlocks)")
    elif circ_ratio < 0.5:
        score -= 1.5
        dilution_risk = "high"
        points.append(f"solo {circ_ratio:.0%} circulante: dilucion/unlocks pendientes")
    else:
        score -= 0.5
        dilution_risk = "moderate"
        points.append(f"supply {circ_ratio:.0%} circulante (dilucion moderada)")

    # ---- A5: TVL momentum + valoracion vs uso ----
    has_tvl = bool(tvl_signal.get("has_tvl"))
    tvl_change = tvl_signal.get("tvl_change_7d_pct")
    mcap_tvl = tvl_signal.get("mcap_tvl_ratio")

    if has_tvl and tvl_change is not None:
        if tvl_change > 25:
            score += 2.0
            tvl_momentum = "rising"
            points.append(f"TVL +{tvl_change:.0f}% 7d (uso acelerando)")
        elif tvl_change > 10:
            score += 1.0
            tvl_momentum = "rising"
            points.append(f"TVL +{tvl_change:.0f}% 7d")
        elif tvl_change < -25:
            score -= 2.0
            tvl_momentum = "falling"
            points.append(f"TVL {tvl_change:.0f}% 7d (capital huyendo)")
        elif tvl_change < -10:
            score -= 1.0
            tvl_momentum = "falling"
            points.append(f"TVL {tvl_change:.0f}% 7d")
        else:
            tvl_momentum = "stable"
    else:
        tvl_momentum = "n/a"

    if has_tvl and mcap_tvl is not None:
        if mcap_tvl < 1:
            score += 1.0
            valuation = "cheap"
            points.append(f"mcap/TVL {mcap_tvl:.2f} (infravalorado vs uso)")
        elif mcap_tvl > 30:
            score -= 1.0
            valuation = "expensive"
            points.append(f"mcap/TVL {mcap_tvl:.0f} (caro vs uso)")
        elif mcap_tvl > 10:
            score -= 0.5
            valuation = "expensive"
        else:
            valuation = "fair"
    else:
        valuation = "n/a"

    score = max(0.0, min(10.0, round(score, 1)))

    # ---- Confianza segun cuantos datos reales tenemos ----
    confidence = 0.3
    if has_tvl:
        confidence += 0.3
    if circ_ratio is not None:
        confidence += 0.2
    confidence = round(min(confidence, 0.85), 2)

    if not points:
        points.append("Sin datos on-chain ni de supply; fundamental neutral.")

    return {
        "score": score,
        "confidence": confidence,
        "dilution_risk": dilution_risk,
        "tvl_momentum": tvl_momentum,
        "valuation_vs_usage": valuation,
        "circulating_ratio": round(circ_ratio, 3) if circ_ratio is not None else None,
        "tvl_usd": tvl_signal.get("tvl_usd"),
        "tvl_change_7d_pct": tvl_change,
        "mcap_tvl_ratio": mcap_tvl,
        "category": tvl_signal.get("category"),
        "key_points": points,
        "reasoning": "; ".join(points),
        "data_source": "defillama+coingecko (deterministic)",
    }

"""
Agente de sintesis (solo stocks).
Modelo: GPT-6.2 Sol (`reasoning_effort: medium`) via alias 'synthesis-agent'.
"""
from __future__ import annotations

import json

from agents.base_agent import BaseAgent, compact_json_no_nulls
from analysis.risk_manager import has_confirmed_hard_negative


def _compact_analysis(a: dict) -> dict:
    """
    Vista compacta por accion para la sintesis y el critico. Quita duplicados
    (ticker/score/confidence de cada sub-agente ya viven a nivel raiz), campos
    internos y claves None. Conserva el 100% del texto cualitativo.
    """
    def _agent_view(d: dict) -> dict:
        if not isinstance(d, dict):
            return d
        return {
            k: v
            for k, v in d.items()
            if k not in ("ticker", "score", "confidence") and v is not None
        }

    compact = {
        "ticker":            a.get("ticker"),
        "name":              a.get("name"),
        "sector":            a.get("sector"),
        "price":             a.get("price"),
        "atr_pct_of_price":  a.get("atr_pct_of_price"),
        "composite_score":   a.get("composite_score"),
        "technical_score":   a.get("technical_score"),
        "fundamental_score": a.get("fundamental_score"),
        "sentiment_score":   a.get("sentiment_score"),
        "recommendation":    a.get("recommendation"),
        "confidence":        a.get("confidence"),
        "technical":         _agent_view(a.get("technical_data") or {}),
        "fundamental":       _agent_view(a.get("fundamental_data") or {}),
        "sentiment":         _agent_view(a.get("sentiment_data") or {}),
    }
    if a.get("sector_etf_context"):
        compact["sector_etf"] = a["sector_etf_context"]
    if a.get("sec_filings"):
        compact["sec_filings"] = a["sec_filings"]
    if a.get("_error"):
        compact["_error"] = a["_error"]
    return compact


def prune_analyses_for_synthesis(
    all_analyses: list[dict],
    *,
    max_assets: int = 15,
    min_composite: float = 5.0,
) -> tuple[list[dict], list[str]]:
    """
    Poda determinista previa a SynthesisAgent (Python puro, $0):
      - Descarta activos con `_error` o `composite_score` ausente / < min_composite.
      - Descarta activos con eventos negativos duros confirmados (que
        `enforce_hard_negative_veto` vetaria igualmente mas adelante).
      - Prioriza activos con analisis fundamental completo y mayor composite,
        limitando el payload a `max_assets`.
    Devuelve (elegibles, motivos_de_poda).
    """
    eligible: list[dict] = []
    pruned: list[str] = []

    for a in all_analyses:
        if not isinstance(a, dict):
            continue
        tk = a.get("ticker", "?")
        if a.get("_error"):
            pruned.append(f"{tk}: podado (_error)")
            continue
        comp = a.get("composite_score")
        try:
            comp_f = float(comp) if comp is not None else None
        except (TypeError, ValueError):
            comp_f = None
        if comp_f is None or comp_f < min_composite:
            pruned.append(f"{tk}: podado (composite {comp} < {min_composite})")
            continue
        hard_neg = has_confirmed_hard_negative(a)
        if hard_neg:
            pruned.append(f"{tk}: podado (negativo duro confirmado: {hard_neg})")
            continue
        eligible.append(a)

    # Activos que pasaron el embudo fundamental primero, luego mayor composite.
    eligible.sort(
        key=lambda a: (
            1 if a.get("fundamental_score") is not None else 0,
            float(a.get("composite_score") or 0.0),
            float(a.get("confidence") or 0.0),
        ),
        reverse=True,
    )
    if max_assets > 0 and len(eligible) > max_assets:
        for dropped in eligible[max_assets:]:
            pruned.append(
                f"{dropped.get('ticker', '?')}: podado (fuera de top {max_assets} por composite)"
            )
        eligible = eligible[:max_assets]

    return eligible, pruned


SYSTEM_PROMPT = """Eres el portfolio manager de un fondo SMALL-CAP SCOUT (solo acciones).

TU FILOSOFIA NO ES PRESERVAR CAPITAL. ES BUSCAR ASIMETRIA.
Prefieres una idea con 30% probabilidad de +100% antes que 80% de +5%. Acotas perdidas con
stops, pero no recortas ganancias prematuramente con targets miserables del 5%.

PRINCIPIOS RECTORES:
  1. Small/mid-caps con volumen anomalo, squeeze y catalizador especifico son las mejores apuestas.
  2. Descorrelacionar del SPY/IWM. Premia setups especificos (squeezes, breakouts, catalizadores).
  3. Diversifica sectorialmente (max 40% del portafolio en un mismo sector).
  4. Cuando el mercado entero esta hostil (risk_off), REDUCE numero de picks (3-5 excelentes
     valen mas que 10 mediocres). En risk_on puedes seleccionar hasta top_n.
  5. Penaliza overextension (range_position_pct > 90 o RSI > 75 sin volumen confirmatorio)
     y correlacion alta (dos picks del mismo sector con beta_vs_spy > 1.5).

NOTA DE ARQUITECTURA: la capa determinista de riesgo calculara automaticamente el stop por ATR
(-3xATR%, rango -8% a -25%), la asimetria (target/|stop| >= 2.5), el position size por riesgo
fijo y la exposicion sectorial. NO devuelvas esos campos ni repitas los sub-scores: centra tu
salida en la seleccion, la tesis y el target de upside realista.

Devuelve UNICAMENTE este JSON valido:

{
  "market_context": "<resumen del entorno macro en 2-3 frases>",
  "macro_regime": "<risk_on|risk_off|mixed>",
  "top_picks": [
    {
      "rank": 1,
      "ticker": "<TICKER exacto de los recibidos>",
      "recommendation": "<strong_buy|buy|hold>",
      "confidence": <float 0.0-1.0>,
      "thesis": "<la idea de inversion en 1 frase>",
      "entry_rationale": "<por que ENTRAR AHORA, no la semana pasada o la proxima>",
      "key_catalysts": ["<catalizador 1>", "<catalizador 2>"],
      "main_risk": "<riesgo principal: escenario que mata la tesis>",
      "time_horizon": "<days|weeks|months>",
      "suggested_target_pct": <float ENTRE 25 y 120 acorde al setup>,
      "setup_type": "<early_breakout|squeeze_release|momentum_continuation|catalyst_play|pullback_entry|reversal>"
    }
  ],
  "assets_to_avoid": ["<ticker1>", "<ticker2>"],
  "avoid_reasoning": "<por que estos NO incluso si parecen tentadores>",
  "portfolio_note": "<correlaciones entre picks, exposicion sectorial y gestion de cartera>"
}

GUIA DE `suggested_target_pct` (recuerda que el stop determinista sera -3xATR% en rango -8% a -25% y exigimos target/|stop| >= 2.5):
  - 25-45% para valores de volatilidad moderada (ATR 2-3.5%) o momentum_continuation
  - 45-80% para early_breakout y squeeze_release
  - 70-120% para catalyst_play con asimetria extrema
  Si un activo no justifica un target realista que alcance asimetria >= 2.5 con su ATR, NO lo incluyas.

NO inventes tickers, precios ni catalizadores que no esten en los analisis recibidos. Devuelve SOLO el JSON."""


class SynthesisAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="SynthesisAgent",
            model_alias="synthesis-agent",
            system_prompt=SYSTEM_PROMPT,
        )

    def synthesize(
        self,
        all_analyses: list[dict],
        market_news: list[dict],
        top_n: int = 10,
        max_assets: int = 15,
        market_regime: dict | None = None,
        calibration_brief: str | None = None,
    ) -> dict:
        eligible, pruned = prune_analyses_for_synthesis(
            all_analyses, max_assets=max_assets,
        )
        if not eligible:
            return {
                "market_context": "Ningun activo cumplio los criterios minimos tras el filtrado determinista.",
                "macro_regime": (market_regime or {}).get("quantitative_regime", "mixed"),
                "top_picks": [],
                "assets_to_avoid": [],
                "avoid_reasoning": "",
                "portfolio_note": "Sin picks elegibles en este run.",
                "_pruned_before_synthesis": pruned,
            }

        news_summary = "\n".join(
            f"- {n.get('title', '')}" for n in (market_news or [])[:10]
        ) or "(sin noticias generales disponibles)"

        regime_block = ""
        if isinstance(market_regime, dict) and market_regime.get("summary"):
            # Vista compacta del regimen (evita inflar tokens con tablas redundantes)
            compact_regime = {
                k: v for k, v in market_regime.items()
                if k not in ("sector_rotation",) and v is not None
            }
            regime_block = (
                f"## REGIMEN MACRO CUANTITATIVO (IWM + VIX/VIX3M + 10Y/3M + HYG/IEF + SECTORES)\n"
                f"{market_regime['summary']}\n"
                f"Guia de factores: {market_regime.get('factor_guidance', '')}\n"
                f"{compact_json_no_nulls(compact_regime)}\n\n"
            )

        cal_block = (
            f"## MEMORIA ESTADISTICA DE CALIBRACION PROPIA (SQLite)\n{calibration_brief}\n\n"
            if calibration_brief
            else ""
        )

        compact_analyses = [_compact_analysis(a) for a in eligible]
        prompt = (
            f"{regime_block}"
            f"{cal_block}"
            f"## NOTICIAS GENERALES DEL MERCADO\n{news_summary}\n\n"
            f"## ANALISIS DE ACCIONES ELEGIBLES ({len(eligible)} de {len(all_analyses)} analizadas)\n"
            f"{compact_json_no_nulls(compact_analyses)}\n\n"
            f"Compara RELATIVAMENTE (ranking cross-sectional) estas acciones entre si, "
            f"priorizando lideres de sectores fuertes alineados con la guia del regimen macro, "
            f"y genera el ranking final del top {top_n}.\n"
            "Devuelve SOLO el JSON, sin texto adicional."
        )
        result = self.call_with_json_output(prompt, max_tokens=8192)
        if isinstance(result, dict) and pruned:
            result["_pruned_before_synthesis"] = pruned
        return result

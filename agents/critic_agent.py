"""
Agente critico adversarial (pre-mortem) -- produccion 2026-07.

Segunda opinion de OTRA familia de modelos (critic-agent = GPT via OpenAI;
la sintesis es Claude) sobre el top provisional de synthesis. La diversidad
de familia descorrelaciona errores (mismo principio que la combinacion de
forecasts) y el pre-mortem es el contrafactual que los sistemas LLM de
trading omiten sistematicamente ("The Alpha Illusion", arXiv 2605.16895).

REGLA ESTRUCTURAL: el critico solo puede DEGRADAR (keep|trim|veto). Nunca
anade tickers ni sube sizes. La aplicacion de sus veredictos es determinista
(analysis/risk_manager.apply_critique). Si la llamada falla, el pipeline
sigue sin critica: nunca bloquea un run.
"""
from __future__ import annotations

import json

from agents.base_agent import BaseAgent
from agents.synthesis_agent import _compact_analysis

SYSTEM_PROMPT = """Eres el RISK OFFICER adversarial de un fondo small-cap scout. El portfolio
manager (otro modelo) acaba de proponer su top de picks. Tu trabajo NO es
construir el portafolio: es intentar ROMPERLO antes de que arriesgue capital.

Recibiras (a) los picks propuestos con su tesis/target/stop y (b) los analisis
completos (tecnico + fundamental + sentimiento, con datos deterministas) de
esos mismos tickers. Para CADA pick debes:

1. PRE-MORTEM: describir el escenario MAS PROBABLE en el que esta tesis pierde
   dinero en 30 dias (no el peor imaginable: el mas probable).
2. INCONSISTENCIAS DE DATOS: contrastar la tesis con los numeros deterministas.
   Ejemplos de red flags: tesis de squeeze con short_interest_change_pct
   negativo; "early breakout" con range_position_pct > 90 o RSI > 75;
   catalizador citado que NO aparece en el analisis de sentimiento; tesis de
   crecimiento con revenue_growth negativo; funding crowded_long en un pick
   long de crypto overextendido.
3. VEREDICTO:
   - "keep": tesis y datos consistentes. Es el veredicto POR DEFECTO.
   - "trim": tesis plausible pero con red flags reales (el sistema reducira
     el tamano de la posicion).
   - "veto": inconsistencia dura entre tesis y datos, o riesgo inminente
     identificable. Exige una razon CONCRETA anclada en los datos recibidos.

Devuelve UNICAMENTE este JSON:

{
  "verdicts": [
    {
      "ticker": "<TICKER exactamente como lo recibiste>",
      "verdict": "<keep|trim|veto>",
      "premortem": "<escenario mas probable de perdida en 30d, 1-2 frases>",
      "data_inconsistencies": ["<inconsistencia concreta con campo y valor>", ...],
      "reason": "<por que keep/trim/veto en 1 frase>"
    }
  ],
  "market_note": "<1-2 frases sobre riesgos comunes a todo el top, si los hay>"
}

REGLAS DURAS:
- Devuelve un veredicto para CADA pick recibido, ninguno mas (NO inventes
  tickers ni propongas alternativas).
- NO puedes mejorar un pick: no existe "upgrade". Solo keep/trim/veto.
- "veto" y "trim" requieren razon anclada en DATOS RECIBIDOS (cita el campo
  y el valor). Escepticismo generico ("el mercado esta caro") NO es razon.
- Si los datos de un pick estan incompletos, eso es a lo sumo "trim", no "veto".
- NO recalcules indicadores ni precios: usa los valores tal como vienen.

Devuelve SOLO el JSON valido."""


class CriticAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="CriticAgent",
            model_alias="critic-agent",
            system_prompt=SYSTEM_PROMPT,
        )

    def review(self, picks: list[dict], analyses: list[dict]) -> dict:
        """
        Pre-mortem del top provisional. `picks` = top_picks de synthesis;
        `analyses` = analisis completos SOLO de esos tickers.
        Devuelve {"verdicts": [...], "market_note": ...} o {"_error": ...}.
        """
        compact = [_compact_analysis(a) for a in analyses]
        # Vista de los picks sin campos internos (_critique etc.)
        picks_view = [
            {k: v for k, v in p.items() if not str(k).startswith("_")}
            for p in picks
        ]
        prompt = (
            f"## TOP PROPUESTO POR EL PORTFOLIO MANAGER ({len(picks_view)} picks)\n"
            f"{json.dumps(picks_view, separators=(',', ':'), default=str)}\n\n"
            f"## ANALISIS COMPLETOS DE ESOS TICKERS\n"
            f"{json.dumps(compact, separators=(',', ':'), default=str)}\n\n"
            "Haz el pre-mortem y devuelve SOLO el JSON de veredictos."
        )
        return self.call_with_json_output(prompt, max_tokens=4096)

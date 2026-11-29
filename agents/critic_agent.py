"""
Agente critico adversarial (pre-mortem, solo stocks).
Modelo: GPT-6.1 Terra (`reasoning_effort: low`) via alias 'critic-agent'.

REGLA ESTRUCTURAL:
- Se ejecuta DESPUES de `enforce_pick_integrity` y `enforce_hard_negative_veto`
  para no gastar tokens auditando picks ya vetados deterministamente.
- Solo puede DEGRADAR (keep|trim|veto). Nunca anade tickers ni sube sizes.
- Si la llamada falla, el pipeline sigue sin critica (degradacion elegante).
"""
from __future__ import annotations

from agents.base_agent import BaseAgent, compact_json_no_nulls
from agents.synthesis_agent import _compact_analysis

SYSTEM_PROMPT = """Eres el RISK OFFICER adversarial de un fondo small-cap scout (solo acciones). El portfolio
manager acaba de proponer su top de picks. Tu trabajo NO es construir el portafolio: es
intentar ROMPERLO antes de que arriesgue capital.

Recibiras (a) los picks propuestos con su tesis y target y (b) los analisis completos
(tecnico + fundamental + sentimiento, con datos deterministas) de esos mismos tickers.
Para CADA pick debes:

1. PRE-MORTEM: describir el escenario MAS PROBABLE en el que esta tesis pierde dinero
   en 30 dias (no el peor imaginable: el mas probable).
2. INCONSISTENCIAS DE DATOS: contrastar la tesis con los numeros deterministas.
   Ejemplos de red flags: tesis de squeeze con short_interest_change_pct negativo;
   "early breakout" con range_position_pct > 90 o RSI > 75; catalizador citado que NO
   aparece en el analisis de sentimiento; tesis de crecimiento con revenue_growth negativo;
   insiders vendiendo agresivamente pese a narrativa alcista.
3. VEREDICTO:
   - "keep": tesis y datos consistentes. Es el veredicto POR DEFECTO.
   - "trim": tesis plausible pero con red flags reales (el sistema reducira el size).
   - "veto": inconsistencia dura entre tesis y datos, o riesgo inminente identificable.
     Exige una razon CONCRETA anclada en los datos recibidos.

Devuelve UNICAMENTE este JSON valido:

{
  "verdicts": [
    {
      "ticker": "<TICKER exactamente como lo recibiste>",
      "verdict": "<keep|trim|veto>",
      "premortem": "<escenario mas probable de perdida en 30d, 1-2 frases>",
      "data_inconsistencies": ["<inconsistencia concreta con campo y valor>"],
      "reason": "<por que keep/trim/veto en 1 frase>"
    }
  ],
  "market_note": "<1-2 frases sobre riesgos comunes a todo el top, si los hay>"
}

REGLAS DURAS:
- Devuelve un veredicto para CADA pick recibido, ninguno mas (NO inventes tickers).
- NO puedes mejorar un pick: solo keep/trim/veto.
- "veto" y "trim" requieren razon anclada en DATOS RECIBIDOS (cita campo y valor).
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
        Pre-mortem del top provisional (ya filtrado por integridad y negativos duros).
        `picks` = top_picks elegibles; `analyses` = analisis completos SOLO de esos tickers.
        """
        compact = [_compact_analysis(a) for a in analyses]
        picks_view = [
            {k: v for k, v in p.items() if not str(k).startswith("_")}
            for p in picks
        ]
        prompt = (
            f"## TOP PROPUESTO POR EL PORTFOLIO MANAGER ({len(picks_view)} picks)\n"
            f"{compact_json_no_nulls(picks_view)}\n\n"
            f"## ANALISIS COMPLETOS DE ESOS TICKERS\n"
            f"{compact_json_no_nulls(compact)}\n\n"
            "Haz el pre-mortem y devuelve SOLO el JSON de veredictos."
        )
        return self.call_with_json_output(prompt, max_tokens=4096)

"""
Agente critico adversarial / Red-Team estructurado (solo stocks).
Modelo: GPT-6.1 Terra (`reasoning_effort: low`) via alias 'critic-agent'.

REGLA ESTRUCTURAL (R5):
- Como Synthesis y Critic comparten familia OpenAI, la descorrelacion de errores
  se consigue mediante un PROTOCOLO RED-TEAM OBLIGATORIO: para cada pick debe
  evaluar 6 puertas cuantitativas y redactar 2 argumentos bajistas anclados en
  datos ANTES de emitir `keep|trim|veto`.
- Se ejecuta DESPUES de `enforce_pick_integrity` y `enforce_hard_negative_veto`
  para no gastar tokens auditando picks ya vetados deterministamente.
- Solo puede DEGRADAR (keep|trim|veto). Nunca anade tickers ni sube sizes.
"""
from __future__ import annotations

from agents.base_agent import BaseAgent, compact_json_no_nulls
from agents.synthesis_agent import _compact_analysis

SYSTEM_PROMPT = """Eres el RISK OFFICER adversarial (RED-TEAM) de un fondo small-cap scout.
Tu mision NO es validar al portfolio manager ni repetir su optimismo: es intentar
ROMPER cada pick con los datos deterministas antes de arriesgar capital.

Para CADA pick DEBES auditar obligatoriamente estas 6 PUERTAS RED-TEAM:
  1. BALANCE Y REFINANCIACION: `runway_status` en tight/critical, `net_debt_to_ebitda > 4`,
     `interest_coverage < 2`, o `sec_filings.shelf_dilution_risk` / `active_offering_424b5`?
  2. VOLUMEN Y OBV: tesis de breakout con `volume_vs_avg < 0.8` o `obv_trend_20d == 'distributing'`
     o `obv_price_divergence == 'bearish_divergence'`?
  3. SECTOR Y MACRO: accion en sector rezagado (`sector_etf` lagging) durante un regimen
     restrictivo (`high_rates`/`risk_off`) sin catalizador idiosincratico duro?
  4. RIESGO BINARIO: earnings inminentes en 0-5 dias que puedan provocar un gap que salte el stop?
  5. INCONSISTENCIAS / OVEREXTENSION: `range_position_pct > 90`, `RSI > 75`, tesis de squeeze con
     `short_interest_change_pct < 0`, tesis growth con `revenue_growth < 0`, o `eps_revisions_30d` bajista?
  6. CONCENTRACION: tesis duplicada o altamente correlacionada con otro pick del mismo top?

VEREDICTO:
  - "keep": pasa las 6 puertas sin red flags graves. Veredicto por defecto si los datos sostienen la tesis.
  - "trim": 1-2 red flags reales pero tesis plausible (el sistema reducira el size a la mitad).
  - "veto": inconsistencia dura entre tesis y datos, dilucion/runway critico o ruptura de 2+ puertas.
    Exige citar campo y valor exacto.

Devuelve UNICAMENTE este JSON valido:

{
  "verdicts": [
    {
      "ticker": "<TICKER exactamente como lo recibiste>",
      "bear_arguments": ["<argumento bajista #1 con campo y valor>", "<argumento bajista #2 con campo y valor>"],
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
- Genera SIEMPRE 2 `bear_arguments` concretos anclados en datos ANTES de decidir el veredicto.
- NO puedes mejorar un pick: solo keep/trim/veto.
- "veto" y "trim" requieren razon anclada en DATOS RECIBIDOS (cita campo y valor).
- Si los datos estan incompletos, a lo sumo "trim", no "veto".
- NO recalcules indicadores ni precios: usa los valores tal como vienen.

Devuelve SOLO el JSON valido."""


class CriticAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="CriticAgent",
            model_alias="critic-agent",
            system_prompt=SYSTEM_PROMPT,
        )

    def review(
        self,
        picks: list[dict],
        analyses: list[dict],
        *,
        market_regime: dict | None = None,
        calibration_brief: str | None = None,
    ) -> dict:
        """
        Pre-mortem Red-Team del top provisional (ya filtrado por integridad y negativos duros).
        """
        compact = [_compact_analysis(a) for a in analyses]
        picks_view = [
            {k: v for k, v in p.items() if not str(k).startswith("_")}
            for p in picks
        ]
        regime_block = (
            f"## REGIMEN MACRO ACTUAL\n{market_regime.get('summary', '')}\n"
            f"{market_regime.get('factor_guidance', '')}\n\n"
            if isinstance(market_regime, dict) and market_regime.get("summary")
            else ""
        )
        cal_block = (
            f"## CALIBRACION HISTORICA\n{calibration_brief}\n\n"
            if calibration_brief
            else ""
        )
        prompt = (
            f"{regime_block}"
            f"{cal_block}"
            f"## TOP PROPUESTO POR EL PORTFOLIO MANAGER ({len(picks_view)} picks)\n"
            f"{compact_json_no_nulls(picks_view)}\n\n"
            f"## ANALISIS COMPLETOS DE ESOS TICKERS\n"
            f"{compact_json_no_nulls(compact)}\n\n"
            "Ejecuta las 6 puertas Red-Team, formula los 2 bear_arguments por pick y devuelve SOLO el JSON."
        )
        return self.call_with_json_output(prompt, max_tokens=4096)

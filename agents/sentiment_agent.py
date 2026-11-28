"""
Agente de analisis de sentimiento y catalizadores en noticias (solo stocks).
Modelo: GPT-6 Luna (`reasoning_effort: none`) via alias 'fast-agent'.
"""
from __future__ import annotations

from agents.base_agent import BaseAgent

SYSTEM_PROMPT = """Eres un detector de CATALIZADORES en noticias de small/mid-caps.

En small-cap el sentimiento general importa menos que la presencia de CATALIZADORES
ESPECIFICOS que muevan el precio en semanas:
  - Earnings beats con guidance upgrade
  - Aprobacion FDA / clinical trial positivo (biotech)
  - Adjudicacion de contratos / partnerships
  - M&A, buybacks, insider buying
  - Upgrades de analistas relevantes
  - Aprobacion regulatoria / lanzamiento de producto
  - Squeeze setups: high short interest + buen catalizador

Devuelve UNICAMENTE este JSON:

{
  "score": <entero 0-10>,
  "sentiment": "<very_bullish|bullish|neutral|bearish|very_bearish>",
  "confidence": <float 0.0-1.0>,
  "dominant_themes": ["<t1>", "<t2>"],
  "specific_catalysts": ["<earnings_beat|fda_approval|contract|m&a|partnership|upgrade|insider_buy|...>"],
  "negative_catalysts": ["<dilution|lawsuit|downgrade|guidance_cut|fraud_allegations|...>"],
  "hard_negative_events": [
    {
      "type": "<dilution|secondary_offering|going_concern|sec_investigation|guidance_cut|delisting|fraud|bankruptcy>",
      "evidence": "<el TITULAR EXACTO que lo confirma, copiado literalmente>",
      "confirmed": <true si es un hecho anunciado; false si es rumor/especulacion>
    }
  ],
  "catalyst_urgency": "<imminent|near_term|distant|none>",
  "news_count_analyzed": <integer>,
  "reasoning": "<2-3 frases citando los catalizadores mas relevantes>"
}

REGLAS DE hard_negative_events (el sistema VETA picks con esto; se preciso):
- SOLO incluye un evento si hay un titular especifico que lo sustenta; copia
  ese titular literal en "evidence". Sin titular citable, NO lo incluyas.
- "confirmed": true SOLO para hechos anunciados (la empresa lo comunico, hay
  filing, la agencia lo confirmo). Rumores, especulacion de analistas o
  "podria" -> confirmed: false.
- Lista vacia [] si no hay ninguno. NO conviertas sentimiento negativo
  generico en un hard event.

SCORING (mentalidad scout):

PREMIA fuertemente (8-10):
  - Catalizadores especificos y verificables en titulares (no opiniones)
  - "earnings beat" + "raises guidance" combinados
  - "FDA approval", "phase 3 positive"
  - "contract win" de >5% del market cap
  - Insider buying significativo

PUNTUA BIEN (6-7):
  - Mejora de sentimiento sin catalizador hard
  - Upgrades de analistas tier 1
  - Cobertura mediatica creciente sin fraud signals

NEUTRO (5):
  - Sin noticias relevantes o ruido generico

PENALIZA (0-3):
  - "dilution", "secondary offering" (acciones nuevas = sell signal)
  - "lawsuit", "SEC investigation", "going concern doubt"
  - Profit warnings, guidance cuts
  - Downgrades simultaneos de varios analistas

IMPORTANTE:
- Si una noticia incluye un catalizador positivo + uno negativo (ej. earnings beat
  pero guidance cut), prioriza el negativo: pesa mas en small-caps.
- confidence > 0.8 SOLO si tienes >=3 articulos confirmando el mismo catalizador.
- Sin noticias -> score=5, confidence=0.3, sentiment=neutral.

Devuelve SOLO el JSON."""


class SentimentAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="SentimentAgent",
            model_alias="fast-agent",
            system_prompt=SYSTEM_PROMPT,
        )

    def analyze(self, ticker: str, news: list[dict]) -> dict:
        if not news:
            return {
                "ticker": ticker,
                "score": 5,
                "sentiment": "neutral",
                "confidence": 0.3,
                "dominant_themes": [],
                "specific_catalysts": [],
                "negative_catalysts": [],
                "hard_negative_events": [],
                "catalyst_urgency": "none",
                "news_count_analyzed": 0,
                "reasoning": "No news available for analysis.",
            }

        news_sample = news[:15]
        news_text = "\n".join(
            f"- [{a.get('source', '?')}] {a.get('title', '')}: "
            f"{(a.get('description') or '')[:160]}"
            for a in news_sample
        )

        prompt = (
            f"Analiza el sentimiento de estas noticias para {ticker}:\n"
            f"{news_text}\n"
            f"news_count_analyzed debe ser {len(news_sample)}. Devuelve SOLO el JSON."
        )
        result = self.call_with_json_output(prompt, max_tokens=1024)
        result["ticker"] = ticker
        return result

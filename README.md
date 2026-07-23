# Stock Agent System — Small-Cap Scout

Sistema autónomo multi-agente para **descubrir small/mid-caps con potencial asimétrico**.

NO es un replicador del SPY "un poco más listo". Es un **scout de alta convicción**: descubre
dinámicamente 20-30 candidatos al día (de un universo de ~150 small/mid-caps + crypto rank 30-150),
los filtra cuantitativamente, los pasa por 3 agentes LLM especializados (técnico / fundamental
growth / catalizadores), Claude Opus 4.8 propone el top, un **crítico adversarial de otra familia**
(GPT) hace el pre-mortem de cada pick (keep/trim/veto), y una capa de riesgo **determinista**
fija stops por ATR y position sizing por riesgo fijo (el LLM solo puede reducir, nunca ampliar).

**Filosofía**: prefiere 30% de probabilidad de +100% sobre 80% de probabilidad de +5%. Acepta
hit-rate del 40-50% si los winners pagan 2-4x los losers.

> **Aviso:** este sistema es una herramienta de análisis automatizado. Los informes generados
> **no constituyen asesoramiento financiero**. Cualquier decisión de inversión es responsabilidad
> del usuario. Small-cap es de **alto riesgo**: espera drawdowns >25% y picks individuales
> que pueden caer 50%+ en días.

---

## Arquitectura

```
APScheduler (cron diario 07:00 Europe/Madrid)
        │
        ▼
collect_data_node
   ├── SCREENER (Python, sin LLM) ─────┐
   │   ├─ stock_screener: filtra ~150 → 20-30 finalistas
   │   │   • market cap $100M-$5B
   │   │   • volumen anómalo, momentum, near 52w high
   │   │   • RSI < 85, no caídas extremas
   │   ├─ crypto_screener: CoinGecko rank 30-150 + momentum
   │   └─ catalyst_screener: earnings ±7d + keywords (FDA/M&A/upgrade)
   │
   └── FETCH (yfinance + CoinGecko) datos completos solo de los finalistas
                                                                       │
        ▼  conditional_edges + Send API  (fan-out paralelo)
        ├──▶ analyze_stock   ── TechnicalAgent  (gpt-4o-mini) — premia momentum temprano, squeezes, volumen anómalo
        │                    └─ FundamentalAgent (Sonnet 4.6) — growth>profit (acepta PE negativo si rev_growth >30%)
        │                    └─ SentimentAgent (gpt-4o-mini) — detecta catalizadores específicos (FDA, earnings, M&A)
        ├──▶ analyze_crypto  ── TechnicalAgent (crypto) — fuerza relativa vs BTC + funding/OI de perps
        │                    └─ Fundamental tokenomics (Python, sin LLM) — TVL momentum + dilución
        │                    └─ SentimentAgent (crypto) — narrativa/catalizadores on-chain
        │                                                    │  fan-in
        ▼                                                    ▼
synthesis_node — Claude Opus 4.8 (thinking adaptativo)
   ├─ Filosofía: ASIMETRÍA, no preservación de capital
   ├─ Exige asymmetry_ratio >= 2.5 para entrar en top
   └─ Diversifica sectorialmente (max 40% por sector)
        │
        ▼
critique_node — critic-agent (GPT, OTRA familia: descorrelaciona errores)
   ├─ Pre-mortem por pick: escenario más probable de pérdida en 30d
   ├─ Contraste tesis vs datos deterministas (inconsistencias)
   └─ Veredicto keep|trim|veto — SOLO puede degradar, nunca añadir/subir
        │
        ▼
risk_mgmt_node — capa DETERMINISTA (sin LLM)
   ├─ Gate de integridad (tickers alucinados/_error/composite<5 → fuera)
   ├─ Veto por negativos duros confirmados (dilución/SEC/hack... con titular citado)
   ├─ Stop = -3×ATR% (clampeado a [-25,-15]) — la volatilidad manda, no la narrativa
   ├─ Size = riesgo_fijo(0.25% capital)/|stop| — LLM/confianza solo reducen
   └─ Caps sectorial (40%) y bruto
        │
        ▼
generate_report_node ──▶ outputs/reports/YYYY-MM-DD_analysis.md (+ _synthesis.json)
        │
        ▼
SQLite (agents.db)  ──▶  asset_analyses, top_picks, alerts, backtest_results, agent_weights

DOMINGO 09:00 ──▶ backtester multi-horizonte (7/14/30/60/90d) ──▶ auto-reweight de pesos
```

Modelos asignados (configurables en `config/litellm_config.yaml`):

| Rol | Alias | Modelo (julio 2026) | Por qué |
|-----|-------|--------------------|---------|
| Technical | `fast-agent` | `gpt-4o-mini` | Barato y suficiente para interpretar indicadores ya calculados |
| Sentiment | `fast-agent` | `gpt-4o-mini` | Clasificación rápida de noticias y catalizadores |
| Fundamental | `mid-agent` | `claude-sonnet-4-6` | Razonamiento sobre ratios financieros (system prompt cacheado) |
| Synthesis | `synthesis-agent` | `claude-opus-4-8` + thinking adaptativo | Decisión final; system prompt cacheado |
| Critic | `critic-agent` | `gpt-5.5` | Pre-mortem adversarial de OTRA familia (descorrelación de errores) |
| Fallback rápido | `fast-agent-fallback` | `gpt-4o` | Respaldo si `fast-agent` cae (router) |
| Fallback medio | `mid-agent-fallback` | `gpt-4o` | Respaldo si `mid-agent` cae (router) |
| Fallback crítico | `critic-agent-fallback` | `gpt-4o` | Respaldo del crítico; si también cae, el run sigue sin crítica |

> **Ya no se usa Google/Gemini**: técnico y sentiment migraron a `gpt-4o-mini`.
> Solo necesitas `ANTHROPIC_API_KEY` + `OPENAI_API_KEY`.

> El **fundamental de crypto NO usa LLM**: es un scorer determinista en Python
> (`analysis/crypto_fundamentals.py`) sobre tokenomics (TVL momentum + ratio de
> supply circulante como proxy de dilución). Misma filosofía que los indicadores.

**Regla de oro:** los collectors y los indicadores se calculan en Python puro.
Los LLMs nunca recalculan números, sólo los interpretan.

### Fuente de datos del screening: yfinance (default) o Polygon

Por defecto el screening usa **yfinance**, que topa el rate-limit de Yahoo (~550
llamadas/ventana), por lo que el universo se limita (`edgar.max_tickers: 200`).

Para screenear **todo el universo sin límite**, activa **Polygon**: su endpoint
*grouped daily* trae el OHLCV de todo el mercado US en 1 llamada/día, que se
guarda en un cache local (`daily_bars`) del que lee el screener (0 llamadas en
vivo). El market cap (que el grouped-daily no incluye) se aplica diferido sobre
los finalistas.

```powershell
# 1. Clave gratis (Basic, sin tarjeta): https://polygon.io/dashboard/signup
#    -> POLYGON_API_KEY=... en .env
# 2. Bootstrap del histórico (~280 llamadas; free tier 5/min -> por tandas)
python main.py update-prices --max-calls 60      # repite hasta "dias pendientes: 0"
# 3. Activa el path en config/watchlist.yaml
#    stock_screener.data_source: "polygon"   (y sube edgar.max_tickers si quieres)
```

Después, cada run refresca el cache de forma incremental (solo los días nuevos).
Si `POLYGON_API_KEY` falta, degrada a yfinance solo.

---

## Setup inicial (Windows / PowerShell)

```powershell
# 1. Entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Dependencias
pip install --upgrade pip
pip install -r requirements.txt

# 3. Configurar API keys (edita .env con tus claves reales)
notepad .env
```

Necesitas (todas tienen tier gratuito):

- `ANTHROPIC_API_KEY`  → https://console.anthropic.com/  (fundamental + síntesis)
- `OPENAI_API_KEY`     → https://platform.openai.com/api-keys  (técnico, sentiment, crítico, fallbacks)
- `NEWS_API_KEY`       → https://newsapi.org/register
- `E2B_API_KEY`        → https://e2b.dev (sólo para `optimize`)
- `ALPHA_VANTAGE_KEY`  → https://www.alphavantage.co/support/#api-key (opcional: oraculo de desempate para confirmar delistings en el backtester; sin ella, los delistings dudosos se reintentan en vez de grabarse como -100%)

### 4. Levantar LiteLLM proxy (Docker)

```powershell
docker compose up -d
# Verificación
curl http://localhost:4000/health/liveliness
```

Si no quieres usar Docker, pon `LITELLM_USE_PROXY=false` en `.env`: el cliente llamará
directamente a cada proveedor usando `litellm` como librería.

---

## Uso diario

```powershell
# Verificar que todo está conectado
python main.py check

# Preview: qué candidatos descubre el screener HOY (sin LLM, sin coste)
python main.py screen

# Ejecutar el pipeline completo (screener → 3 agentes → Opus → informe)
python main.py run

# Ver estado de runs anteriores
python main.py status

# Histórico de scores de un ticker
python main.py history NVDA

# Listar el último informe
python main.py last-report

# Evaluar el rendimiento real de los top picks pasados (multi-horizonte: 7/14/30/60/90d)
python main.py backtest

# Dashboard completo: win rate, alpha, Sharpe, calibración, aporte por agente
python main.py performance
python main.py performance --asset-type crypto

# Ver los pesos del composite score actualmente activos
python main.py weights

# Recalcular automáticamente los pesos en función del rendimiento histórico
python main.py reweight                     # aplica
python main.py reweight --dry-run           # solo muestra
python main.py reweight --horizon 60        # aprender sobre 60d en vez de 30d

# Optimizar pesos de un portfolio en sandbox E2B
python main.py optimize NVDA MSFT AAPL ASML.AS

# Listar alertas pendientes
python main.py alerts

# Arrancar el scheduler autónomo (diariamente a las 07:00 + backtest semanal)
python main.py schedule
```

---

## Personalización

### Universo y criterios de screening

El sistema **no usa una lista fija de tickers**. Edita:

- `config/universe.yaml` — pool base de ~150 small/mid-caps (puedes añadir/quitar libremente).
- `config/watchlist.yaml` — criterios cuantitativos de filtrado (market cap, volumen, momentum,
  catalysts) y pesos del composite score:

```yaml
stock_screener:
  min_market_cap: 100_000_000     # $100M floor
  max_market_cap: 5_000_000_000   # $5B ceiling
  min_avg_volume: 500_000
  any_of:                          # al menos UNO debe cumplirse
    - min_return_1mo: 5.0          # subió ≥5% en 1 mes
    - min_volume_spike: 1.8        # o volumen ≥1.8x media 20d
    - near_52w_high_pct: 15        # o está a <15% del máximo anual
  max_candidates: 25               # tope de candidatos al LLM

crypto_screener:
  min_market_cap_rank: 30          # ni mega-cap (BTC/ETH) ni micro-cap
  max_market_cap_rank: 150
  exclude_stablecoins: true        # fuera USDT/USDC/DAI... (sin asimetría)
  exclude_wrapped_lst: true        # fuera WBTC/stETH/wrapped/liquid-staking
  max_candidates: 10

analysis:
  weights:                         # pesos del composite stock (auto-ajustables)
    technical:   0.50              # timing es lo más importante en small-cap
    fundamental: 0.20              # growth > profitability
    sentiment:   0.30              # catalysts mueven precios pequeños
  weights_crypto:                  # pesos del composite crypto (auto-ajustables)
    technical:   0.50              # timing/fuerza relativa vs BTC + derivados
    fundamental: 0.15              # tokenomics real (TVL momentum + dilución)
    sentiment:   0.35              # narrativa/catalizadores on-chain

risk:
  default_target_pct: [25, 80]     # rango de targets que Opus puede sugerir
  default_stop_pct:   [-15, -25]
  max_position_size_pct: 5.0
```

### Modelos LLM

Cambia los modelos en `config/litellm_config.yaml`. El sistema usa **aliases**
(`fast-agent`, `mid-agent`, `synthesis-agent`) en el código, así que puedes
sustituir el proveedor sin tocar Python.

Ejemplo: cambiar `mid-agent` a GPT-5:

```yaml
- model_name: mid-agent
  litellm_params:
    model: openai/gpt-5
    api_key: os.environ/OPENAI_API_KEY
```

### Umbral de alertas

`ALERT_CONFIDENCE_THRESHOLD=0.80` en `.env` (default). Picks con confianza
mayor o igual generan una entrada en la tabla `alerts`.

---

## Salida

```
outputs/
├── reports/
│   └── 2026-05-22_0701_analysis.md   ← informe diario
└── backtests/
    └── backtest_20260622.md            ← resumen del backtest semanal

storage/
└── agents.db                            ← histórico completo
```

Cada `agent_run` queda registrado con duración, número de activos analizados y
ruta al informe. Cada `top_pick` tiene su `target_price` y `stop_loss` calculados,
listos para que el backtester los evalúe a 30 días.

---

## Métricas que verás (vs métricas de un blue-chip selector)

Para un small-cap scout las métricas relevantes NO son las clásicas (Sharpe alto, alpha
estable). Lo importante:

| Métrica | Objetivo scout | Por qué |
|---|---|---|
| **Homerun rate** | >10% | % de picks que dan ≥+30% en 30d. Es donde está el alpha. |
| **Winner/Loser ratio** | >2.0 | Avg winner ÷ |avg loser|. Hit rate 40% con ratio 3 = rentable. |
| **Sortino ratio** | >1.5 | Mejor que Sharpe: solo penaliza volatilidad NEGATIVA. |
| **Max drawdown** | aceptable hasta -25-30% | Small-caps son volátiles; lo importante es recuperarse. |
| **Disaster rate** | <15% | % de picks que caen ≥-25%. Por encima, el sistema es imprudente. |
| Alpha vs IWM | >0 | Russell 2000, no SPY. Es la benchmark justa. |

`python main.py performance` muestra todo esto + calibración de confidence y contribución
de cada agente.

---

## Features adicionales sobre el prompt original

- **Screening dinámico** stock + crypto + catalysts (earnings ±7d + keywords FDA/M&A/upgrade).
- **Universo curado** de ~150 small/mid-caps por sectores (`config/universe.yaml`).
- **Prompts pivotados a scout**: TechnicalAgent premia momentum temprano y squeezes,
  FundamentalAgent premia growth (acepta PE negativo), SentimentAgent detecta catalizadores
  específicos, SynthesisAgent exige `asymmetry_ratio >= 2.5` para entrar al top.
- **Indicadores scout**: beta vs SPY, correlación vs SPY, bollinger squeeze detector,
  days since 52w high/low, ATR/price ratio, volume z-score.
- **Crypto al nivel de equities** (overhaul Fase 5):
  - **Fuerza relativa vs BTC**: en cripto todo se mide contra Bitcoin como benchmark
    (`rel_strength_vs_btc_pct`, `beta_vs_btc`, `corr_vs_btc`), no contra SPY/IWM.
  - **Fundamental de tokenomics** (determinista, sin LLM): TVL momentum on-chain
    (DefiLlama) + ratio mcap/TVL + proxy de dilución por supply circulante. Reemplaza
    la antigua constante neutral.
  - **Derivados**: funding rate + open interest de perps (binance vía `ccxt`) →
    señal contrarian de posicionamiento (`crowded_long`/`crowded_short`).
  - **Rotación de narrativa/sector** (CoinGecko categories) inyectada en la síntesis.
  - **Filtro de exclusión** de stablecoins / wrapped / liquid-staking tokens.
  - **Prompts crypto-específicos** (técnico y sentiment) en vez de reusar los de equities.
- **Position sizing automático** sugerido por Opus (1-5% según convicción).
- **Singletons de agentes** para no reconfigurar el cliente HTTP en cada Send.
- **Rate limiter token-bucket** para CoinGecko free tier.
- **Backtester multi-horizonte** (7 / 14 / 30 / 60 / 90 días) con benchmark IWM (small-cap)
  + SPY como referencia.
- **Dashboard de performance scout**: homerun rate, winner/loser ratio, Sortino, max DD del
  portafolio simulado, calibración de confidence. Comando `python main.py performance`.
- **Capa de medición (Fase 1)**: entrada *ejecutable* (Open de la sesión siguiente, no el
  cierre previo — sin look-ahead del gap); *shadow-tracking* del retorno forward de TODOS los
  analizados (muestra descensurada para el reweight); *scorecard del crítico* (¿los `veto`
  rinden peor que los `keep`?) y *valor de selección* (¿la síntesis+crítico baten al top por
  composite puro?). Persistido en `shadow_results` / `critic_verdicts`.
- **Auto-reweighting**: los pesos del composite (tech/fund/sent) se recalculan automáticamente
  a partir de la correlación score-vs-outcome (fuente *shadow*, gate de 100 muestras).
  Persiste histórico para auditoría.
- **Módulo de alertas** en BD + CLI `alerts`.
- **Optimización mean-variance** en sandbox E2B (`optimize`).
- **CLI Rich** con `screen`, `run`, `status`, `history`, `last-report`, `check`, `performance`,
  `weights`, `reweight`, `backtest`, `alerts`, `optimize`.
- **Modo proxy / directo** seleccionable por variable de entorno (`LITELLM_USE_PROXY`).
- **Fix automático** del bug de `temperature` rechazado por Opus 4.7.
- **Manejo robusto de fallos de agente**: una llamada LLM fallida no contamina el
  composite como pick neutral; se renormaliza sobre los agentes que respondieron y,
  si fallan todos, el activo se marca `error` en vez de colarse al top.
- **Fallbacks de modelo de 3 niveles** vía router de LiteLLM (`fast-agent-fallback`,
  `mid-agent-fallback`, `synthesis-agent` con respaldo).

---

## Estructura del proyecto

```
stock-agent-system/
├── agents/              # Agentes LLM
│   ├── base_agent.py
│   ├── technical_agent.py
│   ├── fundamental_agent.py
│   ├── sentiment_agent.py
│   ├── synthesis_agent.py
│   └── supervisor_agent.py    # LangGraph
├── analysis/            # Indicadores y scorers deterministas (sin LLM)
│   ├── indicators.py
│   ├── crypto_fundamentals.py   # tokenomics: TVL momentum + dilución
│   └── performance.py           # métricas scout + auto-reweight
├── backtesting/         # Evaluación de picks pasados
│   └── backtester.py
├── collectors/          # Datos de mercado (sin LLM)
│   ├── stock_collector.py
│   ├── crypto_collector.py
│   ├── derivatives_collector.py # funding rate + open interest (ccxt/binance)
│   ├── onchain_collector.py     # TVL momentum (DefiLlama, free)
│   ├── narrative_collector.py   # rotación de narrativa/sector (CoinGecko)
│   └── news_collector.py
├── config/
│   ├── litellm_config.yaml
│   └── watchlist.yaml
├── sandbox/             # E2B para código quant en contenedor
│   └── e2b_runner.py
├── scheduler/
│   └── scheduler.py
├── storage/             # SQLite + SQLAlchemy
│   └── db.py
├── outputs/
│   ├── reports/
│   └── backtests/
├── tests/
│   └── smoke_test.py
├── .env / .env.example
├── docker-compose.yml
├── main.py              # Typer + Rich CLI
└── requirements.txt
```

---

## Solución de problemas

| Problema | Solución |
|----------|----------|
| `pandas-ta` ImportError sobre `NaN` | usa `pandas-ta>=0.4.71b0` con `numpy>=2.2.6` (ya pinned en `requirements.txt`). El error `cannot import NaN` venía de la `pandas-ta` antigua con numpy 2.x; la beta actual ya lo soporta — NO bajes numpy por debajo de 2.0 |
| 404 en LiteLLM proxy | revisa que `model_name` en YAML coincida con el alias usado |
| Opus 4.7 devuelve 400 | `drop_params: true` ya está activo; si pasas temperature directo, el código lo omite |
| CoinGecko 429 | el rate limiter respeta `Retry-After`; reduce `coins:` en watchlist si persiste |
| yfinance vacío | reintentos automáticos; algunos tickers europeos sólo tienen datos limitados |
| `ccxt` no instalado | opcional: los derivados (funding/OI) se desactivan solos y el pipeline sigue sin romper. Instálalo con `pip install ccxt` si quieres la señal de posicionamiento |

---

_Stack: LangGraph 0.2 · LiteLLM 1 · yfinance · pandas-ta · ccxt · APScheduler · SQLite · Typer + Rich · E2B_

# Manual de puesta en marcha — Stock Agent System (Small-Cap Scout)

Guia practica para dejar el sistema funcionando **desde cero hasta el primer informe**.
Si solo tienes una tarde, sigue las secciones 1 → 6 en orden y estaras operativo.

> El sistema descubre cada dia 20-30 small/mid-caps + cryptos con potencial asimetrico,
> los analiza con 3 agentes LLM + un sintetizador (Opus) y guarda picks con target/stop/sizing.
> **No es asesoramiento financiero.** Small-cap = alto riesgo (drawdowns >25% son normales).

---

## 0. Resumen de lo que necesitas (TL;DR)

| Necesidad | Minimo para arrancar |
|---|---|
| **Software** | Python 3.11+ (probado en 3.12), Docker Desktop, conexion a internet |
| **Claves OBLIGATORIAS** | `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` |
| **Claves recomendadas** | `OPENAI_API_KEY` (fallback), `NEWS_API_KEY` (sentiment), `SEC_EDGAR_USER_AGENT` (fundamentales) |
| **Claves opcionales** | `ALPHA_VANTAGE_KEY` (oraculo de delisting), `E2B_API_KEY` (solo comando `optimize`) |
| **Tiempo de setup** | ~20-30 min (la mayoria es crear cuentas para las API keys) |
| **Coste** | Las APIs tienen tier gratuito. El gasto real son los tokens LLM de `run` (~unos centimos a pocos $ por ejecucion, segun nº de candidatos) |

Datos de mercado (precios, crypto, on-chain, short interest) **no necesitan clave**:
yfinance, CoinGecko, DefiLlama, FINRA y Binance (via ccxt) son gratuitos y sin registro.

---

## 1. Requisitos de software

1. **Python 3.11 o superior** (recomendado 3.12).
   Verifica: `python --version`
2. **Docker Desktop** (para el proxy LiteLLM). Debe estar **arrancado** antes del paso 5.
   Verifica: `docker --version`
3. **Windows + PowerShell** (el proyecto esta probado aqui; los comandos de abajo son PowerShell).

> Si no quieres usar Docker, puedes saltar el proxy poniendo `LITELLM_USE_PROXY=false`
> en `.env` (modo directo). **No recomendado**: pierdes el router de fallbacks y los alias.

---

## 2. Que APIs se necesitan y para que

| Clave (.env) | ¿Obligatoria? | Para que se usa | Donde conseguirla |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | **SI** | Agente fundamental (Sonnet 4.6) + sintesis final (Opus 4.8). Sin ella el pipeline no decide picks. | https://console.anthropic.com/ |
| `GOOGLE_API_KEY` | **SI** | Agente tecnico y de sentimiento (Gemini 3.5 Flash). Sin ella no hay analisis tecnico/sentiment. | https://aistudio.google.com/apikey |
| `OPENAI_API_KEY` | Recomendada | Critico adversarial (gpt-5.5) + fallbacks (gpt-4o / gpt-4o-mini) si Gemini o Claude fallan. Sin ella no hay pre-mortem y una caida del proveedor primario tumba ese nodo. | https://platform.openai.com/api-keys |
| `NEWS_API_KEY` | Recomendada | Noticias para el SentimentAgent y los catalizadores. Sin ella el sentiment se degrada (menos contexto de catalysts). | https://newsapi.org/register |
| `SEC_EDGAR_USER_AGENT` | Recomendada | Fundamentales fiables + insiders (Form 4) via SEC EDGAR. **Formato obligatorio: `Nombre Apellido email@dominio.com`** (EDGAR bloquea la IP si no te identificas). Sin ella se usa solo yfinance. | Gratis, solo tu nombre real + email |
| `ALPHA_VANTAGE_KEY` | Opcional | Oraculo de desempate del backtester: confirma un delisting antes de grabar un -100% (protege Sortino/MaxDD/auto-reweight de falsos positivos de Yahoo). Sin ella, los delistings dudosos se reintentan en vez de grabarse. | https://www.alphavantage.co/support/#api-key |
| `E2B_API_KEY` | Opcional | Solo para `python main.py optimize` (optimizacion de cartera en sandbox). No afecta al pipeline diario. | https://e2b.dev |

**Para empezar mañana, el minimo viable es `ANTHROPIC_API_KEY` + `GOOGLE_API_KEY`.**
Las recomendadas mejoran calidad y robustez; las opcionales son features puntuales.

---

## 3. Instalacion

```powershell
# (desde la carpeta stock-agent-system)

# 1. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

> Nota sobre `pandas-ta`/`numpy`: el `requirements.txt` ya fija `pandas-ta>=0.4.71b0`
> con `numpy>=2.2.6`. **No bajes numpy por debajo de 2.0** o pandas-ta fallara al importar.

---

## 4. Configurar las claves (`.env`)

```powershell
# Copia la plantilla y editala con tus claves reales
Copy-Item .env.example .env
notepad .env
```

Rellena al menos estas dos lineas (sustituye `REEMPLAZAR`):

```env
ANTHROPIC_API_KEY=sk-ant-...tu_clave...
GOOGLE_API_KEY=...tu_clave...
```

Recomendado tambien:

```env
OPENAI_API_KEY=sk-...tu_clave...
NEWS_API_KEY=...tu_clave...
SEC_EDGAR_USER_AGENT=Nombre Apellido tuemail@dominio.com
```

El resto de variables (`LITELLM_*`, `SQLITE_DB_PATH`, `REPORTS_DIR`,
`ALERT_CONFIDENCE_THRESHOLD`, `MAX_PARALLEL_ANALYSES`) ya traen valores por defecto
correctos; no hace falta tocarlas para arrancar.

---

## 5. Levantar el proxy LiteLLM (Docker)

El proxy traduce los **alias** (`fast-agent`, `mid-agent`, `synthesis-agent`) a los
proveedores reales y gestiona los fallbacks. Debe estar corriendo durante `run`.

```powershell
# Docker Desktop debe estar abierto
docker compose up -d

# Verificar que responde (espera ~20s a que arranque)
curl http://localhost:4000/health/liveliness
```

Si devuelve un 200 / "alive", el proxy esta listo. Lee `config/litellm_config.yaml`
y las claves desde tu `.env` automaticamente (`env_file: .env`).

---

## 6. Verificar todo y primer uso

```powershell
# 1. Comprueba claves + conectividad con el proxy
python main.py check

# 2. PREVIEW gratis (sin LLM, sin coste): que candidatos descubre el screener HOY
python main.py screen

# 3. Pipeline completo (screener -> 3 agentes -> Opus -> informe). ESTO consume tokens.
python main.py run
```

- `check` debe mostrar `OK` en las claves configuradas y en "LiteLLM proxy".
- `screen` es ideal para validar la conexion de datos (yfinance/CoinGecko) **sin gastar** LLM.
- `run` genera el informe en `outputs/reports/AAAA-MM-DD_HHMM_analysis.md` y persiste
  los picks en `storage/agents.db`.

---

## 7. Operacion: manual vs autonoma

### Manual (cuando quieras)
```powershell
python main.py run            # ejecuta el analisis una vez
python main.py last-report    # muestra el ultimo informe
python main.py status         # ultimos runs + picks + alertas
python main.py alerts         # alertas de alta conviccion pendientes
python main.py history NVDA   # historico de scores de un ticker
```

### Autonoma (recomendada para "que funcione solo")
```powershell
python main.py schedule       # arranca el scheduler (Ctrl+C para parar)
```
El scheduler (zona horaria **Europe/Madrid**) hace:
- **Cada dia 07:00** → pipeline completo (`run`).
- **Domingo 09:00** → backtest multi-horizonte de picks antiguos + auto-reweight de pesos.

> Para que sea verdaderamente "siempre activo", deja la ventana de `schedule` abierta,
> o registra `python main.py schedule` como tarea programada / servicio de Windows.
> El proxy Docker (`docker compose up -d`) ya se reinicia solo (`restart: unless-stopped`).

---

## 8. Backtesting y rendimiento (a partir del dia 7+)

Los picks necesitan tiempo de mercado antes de poder evaluarse:

```powershell
python main.py backtest        # evalua picks que ya cumplen 7/14/30/60/90 dias
python main.py performance      # dashboard: win rate, homerun%, Sortino, alpha vs IWM...
python main.py weights          # pesos del composite actualmente activos
python main.py reweight --dry-run   # que pesos sugiere el historico (sin aplicar)
python main.py reweight             # aplica los pesos aprendidos
```

- El **backtest** descuenta costes realistas (comision + slippage, ida y vuelta:
  ~100 pb en stock, ~130 pb en crypto, ~14 pb en el benchmark IWM) y trata los
  **delistings confirmados** como perdida (-100%), evitando el sesgo de supervivencia.
- El **auto-reweight** necesita ≥20 picks backtesteados a un horizonte para actuar.
- "Sin datos de backtest todavia" en `performance` es normal hasta que pasen 7+ dias
  desde tu primer `run`.

---

## 9. Que se puede personalizar (opcional)

- `config/universe.yaml` — pool base de ~150 small/mid-caps (anade/quita tickers).
- `config/watchlist.yaml` — criterios de screening (market cap, volumen, momentum,
  catalysts), pesos del composite y parametros de riesgo/backtesting.
- `config/litellm_config.yaml` — que modelo real hay detras de cada alias (puedes
  cambiar de proveedor sin tocar el codigo Python).

---

## 10. Checklist "para mañana"

- [ ] Python 3.11+ instalado (`python --version`).
- [ ] Docker Desktop instalado y **arrancado**.
- [ ] `.venv` creado y `pip install -r requirements.txt` sin errores.
- [ ] `.env` con al menos `ANTHROPIC_API_KEY` y `GOOGLE_API_KEY` reales.
- [ ] `docker compose up -d` y `curl http://localhost:4000/health/liveliness` responde.
- [ ] `python main.py check` → todo en verde.
- [ ] `python main.py screen` lista candidatos (datos de mercado OK).
- [ ] `python main.py run` genera un informe en `outputs/reports/`.
- [ ] (Para dejarlo solo) `python main.py schedule` arrancado.

---

## 11. Problemas comunes

| Sintoma | Solucion |
|---|---|
| `python main.py check` marca claves NO CONFIGURADO | Siguen con `REEMPLAZAR` en `.env`; pon las claves reales. |
| `LiteLLM proxy` en rojo | Docker no esta arrancado, o el contenedor aun no termino de iniciar (espera 20s). Revisa `docker compose ps` y `docker compose logs litellm`. |
| 404 en el proxy | El `model_name` del codigo no coincide con un alias de `config/litellm_config.yaml`. |
| `pandas-ta` ImportError sobre `NaN` | Usa la version pin del `requirements.txt`; no degrades numpy por debajo de 2.0. |
| CoinGecko 429 (rate limit) | El rate limiter respeta `Retry-After`; si persiste, baja `max_candidates` en el crypto_screener. |
| yfinance devuelve vacio para un ticker | Reintentos automaticos; algunos tickers europeos tienen datos limitados. |
| `ccxt` no instalado | Los derivados (funding/OI de crypto) se desactivan solos; el pipeline sigue. Instala con `pip install ccxt` si los quieres. |
| EDGAR no trae fundamentales/insiders | Falta `SEC_EDGAR_USER_AGENT` con formato `Nombre Apellido email`; sin el se usa solo yfinance. |
| El backtest no graba un -100% esperado | Es deliberado: sin `ALPHA_VANTAGE_KEY` (o si AV no confirma), un posible delisting se reintenta en vez de grabarse, para no corromper las metricas. |

---

_Stack: LangGraph · LiteLLM (proxy Docker) · yfinance · CoinGecko · pandas-ta · ccxt ·
APScheduler · SQLite · Typer + Rich. Modelos: Gemini 3.5 Flash, Claude Sonnet 4.6, Claude Opus 4.8, GPT-5.5 (crítico)._

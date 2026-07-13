# Glosario del scout — trading para principiantes

Diccionario de todos los términos que aparecen en el informe (`.md` y `.html`) y
en el panel de rendimiento. Pensado para alguien que **empieza de cero**. Cada
entrada dice **qué es**, con un **ejemplo**, y **por qué importa** para elegir un pick.

> Recuerda la filosofía del sistema: es un **scout de small-caps** (empresas
> pequeñas) que busca **asimetría** — pocas ideas que puedan multiplicar, asumiendo
> que muchas fallarán. No busca acertar siempre; busca que cuando acierte, gane mucho.

---

## 1. Los conceptos que decides mirar primero

### Pick
Una **idea de inversión** que el sistema recomienda: un ticker (empresa o cripto)
con su tesis, objetivo y stop. "Top 3 picks" = las 3 mejores ideas de hoy.

### Composite (score compuesto, 0-10)
La **nota global** de una idea. Combina tres análisis con pesos:
**Técnico 50% + Fundamental 20% + Sentimiento 30%** (en cripto: 50/15/35).
- *Ejemplo:* Composite 7,1/10 = idea buena; 4,5 = mediocre; el sistema descarta < 5.
- *Por qué importa:* es el primer filtro de calidad. 🟢 ≥6,5 · 🟡 4-6,5 · 🔴 <4.

### Confianza (confidence, %)
Cómo de **seguro** está el sistema de esa idea, según cuántos datos tenía y si los
tres análisis coinciden.
- *Ejemplo:* 60% de confianza = convicción media.
- *Por qué importa:* modula el tamaño; baja confianza → posición más pequeña.

### Asimetría (asymmetry ratio, "X : 1")
**Cuánto puedes ganar por cada unidad que arriesgas.** Se calcula objetivo ÷ stop.
- *Ejemplo:* objetivo +60%, stop −20% → asimetría 3:1 (ganas 3 por cada 1 que arriesgas).
- *Por qué importa:* es la regla nuclear del scout. **Solo entran ideas con ≥2,5:1.**
  Con asimetría 3:1 puedes acertar solo el 40% de las veces y aun así ganar dinero.

### Tamaño de posición (position size, %)
**Qué porcentaje de tu capital** pones en esa idea. Lo calcula el sistema (no el LLM)
para que **cada idea arriesgue lo mismo** (ver *riesgo por operación*).
- *Ejemplo:* tamaño 0,6% sobre un capital de 10.000 € = pones ~60 € en esa idea.
  Nunca supera el 5%.
- *Por qué importa:* evita que una sola idea te hunda la cartera.

---

## 2. El "plan de trade": entrada, objetivo, stop

### Entrada (entry)
El **precio al que comprarías**. En el informe aparece el precio de referencia del
momento del análisis.

### Objetivo (target, "+X%")
El precio al que **venderías con ganancia**. Es una orden que pones por arriba.
- *Ejemplo:* objetivo +55% → si compras a 6,55 $, vendes a ~10,15 $.

### Stop / Stop-loss ("−X%")
El precio al que **sales para cortar la pérdida** si la idea va mal. Es una orden
automática por debajo de tu entrada.
- *Ejemplo:* stop −21% → si compras a 6,55 $, sales a ~5,16 $ y no pierdes más.
- *Por qué importa:* en small-cap el stop es tu red de seguridad. El sistema lo
  ancla a la **volatilidad real** del activo (ver ATR), no a un número redondo.

### Horizonte (time horizon)
Cuánto tiempo esperas mantener la posición: **días / semanas / meses**.

### Setup (tipo de configuración técnica)
El **patrón** por el que la idea es atractiva ahora. Los tipos que usa el sistema:
- **early_breakout** — rompiendo al alza una zona lateral, con volumen. Entrada temprana.
- **squeeze_release** — sale de una compresión de volatilidad (ver *Bollinger squeeze*).
- **momentum_continuation** — tendencia ya en marcha que hace una pausa y sigue.
- **catalyst_play** — setup técnico esperando un evento (earnings, FDA, fusión).
- **pullback_entry** — la tendencia sigue intacta y retrocede a una media móvil (entrada con descuento).
- **reversal** — posible giro al alza tras una caída (doble suelo, divergencia).
- **exhaustion** — señales de agotamiento; **NO entrar** (el sistema lo penaliza).

---

## 3. Indicadores TÉCNICOS (miran el precio y el volumen)

### RSI (Relative Strength Index, 0-100)
Mide si un activo está **sobrecomprado** (subió mucho y rápido) o **sobrevendido**.
- >70 = sobrecomprado (cuidado, puede corregir); <30 = sobrevendido (puede rebotar).
- El scout busca RSI **45-65**: subiendo pero con recorrido, no agotado.

### MACD
Indicador de **cambio de tendencia**. Cuando cruza al alza ("bullish crossover") es
señal de que el momentum se vuelve positivo.

### EMA (media móvil exponencial: EMA20, EMA50, EMA200)
El **precio medio** de las últimas 20/50/200 sesiones. Si el precio está por encima
de sus EMAs y estas están ordenadas (20>50>200), la tendencia es alcista.

### ADX (0-100)
Mide la **fuerza** de la tendencia (no la dirección). >25 = tendencia fuerte.

### Bollinger Bands y "squeeze"
Bandas que se estrechan y ensanchan según la volatilidad. Un **squeeze** (banda muy
estrecha) significa **calma antes de la tormenta**: suele preceder a un movimiento
grande. `squeeze_active` es una de las señales más buscadas por el scout.

### ATR (Average True Range) y ATR% (atr_pct_of_price)
El **rango medio que se mueve el precio al día**, en valor absoluto (ATR) o como %
del precio (ATR%).
- *Ejemplo:* ATR% 7% = de media se mueve ±7% diario → activo volátil.
- *Por qué importa:* el sistema calcula el **stop = −3 × ATR%**. Un activo que se
  mueve 7%/día necesita un stop más ancho (~−21%) para no salir por ruido normal.

### Volumen y volume spike / volume z-score
Cuántas acciones se negocian. Un **spike** (p.ej. 2x la media) indica que
**alguien grande está entrando**. "Sin volumen no hay convicción."

### Momentum
La **inercia** del precio: cuánto ha subido en 1 mes / 3 meses. El scout premia
momentum **temprano** (+15% en 1 mes), no el ya agotado (+80%).

### Momentum residual
Momentum "**limpio**": el retorno propio del activo tras quitarle lo que se movió
solo por acompañar al mercado. Detecta fuerza real de la empresa, no del índice.

### Beta y correlación (vs SPY / IWM / BTC)
- **Beta** — cuánto se mueve el activo respecto al mercado. Beta 1,5 = se mueve un
  50% más que el índice. El scout quiere beta alta (más recorrido).
- **Correlación** — si se mueve *sincronizado* con el mercado. Correlación baja =
  **descorrelacionado** = su movimiento es propio (alpha, ver abajo).

---

## 4. Indicadores FUNDAMENTALES (miran el negocio)

### Revenue growth (crecimiento de ingresos)
Cuánto crecen las ventas año contra año. El scout es **growth**: premia >30% anual
aunque la empresa aún pierda dinero.

### PE ratio (precio/beneficio)
Cuántos años de beneficios cuesta la empresa. **PE negativo** = pierde dinero; el
scout lo acepta si el crecimiento es fuerte (como Amazon en sus inicios).

### Profit margin (margen de beneficio)
Qué % de las ventas se convierte en beneficio. Márgenes muy negativos (quema de
caja sin justificación) = mala señal.

### Debt to equity (deuda/capital)
Cuánta deuda tiene respecto a su capital propio. Alto en sectores intensivos
(biotech, semis) es normal; >5 (500%) en otros sectores es peligroso.

### Short interest y days-to-cover
- **Short interest (% del float)** — qué % de las acciones están **apostadas a la
  baja** (vendidas en corto). >20% = mucha gente apuesta a que caiga.
- **Days-to-cover** — cuántos días tardarían esos bajistas en recomprar. Alto =
  combustible para un *squeeze* (ver abajo).

### Short squeeze
Cuando un activo muy apostado a la baja **sube** y los bajistas se ven forzados a
recomprar para cortar pérdidas, lo que **empuja el precio aún más arriba**. Con un
catalizador, puede dar +50% en un día. Uno de los setups más asimétricos.

### Insider buying (compras de directivos)
Cuando los **directivos de la empresa compran sus propias acciones** (código P en
los formularios SEC Form 4). Compran raro; cuando lo hacen, es señal de convicción.

### SUE (Standardized Unexpected Earnings)
Mide una **sorpresa de beneficios** grande respecto a lo esperado. Predice que el
precio siga subiendo tras el reporte ("PEAD" o post-earnings drift).

### Catalizador (catalyst)
Un **evento concreto** que puede mover el precio en semanas: earnings, aprobación
de la FDA, una fusión, un contrato grande, un listado en exchange. El scout busca
ideas con catalizador **inminente**.

---

## 5. Términos de CRIPTO

### Fuerza relativa vs BTC (rel_strength_vs_btc)
En cripto **todo se mide contra Bitcoin**. Si una altcoin sube más que BTC, "lidera
la rotación" (el capital está entrando ahí). Si sube menos, va rezagada.

### TVL (Total Value Locked) y mcap/TVL
- **TVL** — cuánto dinero real hay depositado en el protocolo. Su crecimiento = uso real.
- **mcap/TVL** — valoración vs uso. <1 = barato respecto a lo que se usa; >30 = caro.

### Funding rate y open interest (derivados)
- **Funding rate** — coste de mantener posiciones apalancadas en futuros perpetuos.
  Muy positivo = demasiados alcistas apalancados ("**crowded long**", riesgo de caída).
- **Open interest** — tamaño del mercado de futuros. Creciente + precio subiendo =
  dinero nuevo (confirmación).

### Dilución / unlock
Cuando entran **nuevas monedas en circulación** (por vesting o desbloqueos),
diluyendo a los holders actuales. Presión de venta. El sistema lo penaliza.

---

## 6. Cómo el sistema DECIDE (capa de riesgo y crítico)

### Veto por negativos duros
El sistema **descarta** automáticamente un pick si detecta un evento negativo
**confirmado** con titular citado: dilución, "going concern" (dudas de continuidad),
investigación de la SEC, recorte de previsiones, hack, exploit... No compras la mala
noticia.

### Crítico adversarial (pre-mortem)
Una **segunda opinión** de otro modelo (de familia distinta al que decide) que
intenta **romper cada idea** antes de aprobarla: describe el escenario más probable
de pérdida y contrasta la tesis con los datos. Emite:
- **keep (validado)** — tesis y datos coherentes.
- **trim (reducido)** — plausible pero con banderas rojas → el sistema **reduce el tamaño**.
- **veto** — inconsistencia dura → **fuera del top**.

### Riesgo por operación (risk per trade, %)
El % de tu capital que **aceptas perder** si una idea toca su stop. El sistema lo
fija igual para todas (p.ej. 0,25%) y de ahí deriva el tamaño: *size = riesgo ÷ stop*.
- *Por qué importa:* hace que un pick volátil y uno tranquilo **arriesguen lo mismo**
  en euros, aunque sus stops sean distintos. Es la clave para no arruinarse.

### Régimen de mercado (macro regime)
El "clima" general: **risk_on** (apetito de riesgo, más picks), **risk_off** (miedo,
menos picks y más defensivo), **mixed** (mixto).

### 🆕 Nueva idea vs 🔄 Seguimiento
- **Nueva idea** — un ticker que NO estaba entre los picks de las últimas ~2 semanas.
- **Seguimiento** — un ticker **ya señalado antes** que vuelve a salir. NO es una
  orden de comprar otra vez: el informe muestra cómo evolucionó su score y una
  **guía** (mantener / valorar añadir / vigilar salida). Si ya compraste con la
  señal original, no dupliques la posición por inercia.
- **Ideas previas fuera del top** — señales recientes que hoy **no** repiten. Si
  su score se hundió o la recomendación cambió a venta, es tu **señal de salida**
  para la posición que ya tienes; si simplemente no pasaron el screener, se
  mantiene el plan original (stop/target del día del pick).

---

## 7. Métricas de RENDIMIENTO (panel `performance`)

Estas aparecen cuando evalúas el histórico (`python main.py performance`), no en el
informe diario. Para un scout, las clásicas importan menos que estas:

### Win rate (tasa de acierto, %)
% de picks que acabaron en ganancia. **Ojo:** en un scout, un win rate del 45% es
ACEPTABLE si los aciertos pagan mucho más que los fallos (ver W/L ratio).

### Winner/Loser ratio (W/L)
Ganancia media de los aciertos ÷ pérdida media de los fallos. **Objetivo >2.**
Con W/L de 3, aciertas 4 de 10 y aun así ganas.

### Homerun rate (%)
% de picks que dan **≥+30% en 30 días**. Es donde vive el alpha del scout. Objetivo >10%.

### Disaster rate (%)
% de picks que **caen ≥−25%**. Si supera el 15%, el sistema está siendo imprudente.

### Alpha
Cuánto **bate al índice de referencia** (IWM para small-caps USA, BTC para cripto).
Alpha +5% = ganaste un 5% más que si hubieras comprado el índice.

### Benchmark (IWM / SPY / BTC)
El índice contra el que te comparas. **IWM** = Russell 2000 (small-caps, la
referencia justa para este scout). **SPY** = S&P 500. **BTC** = Bitcoin (cripto).

### Sharpe y Sortino ratio
Miden **rentabilidad ajustada al riesgo**. Sortino es mejor para un scout porque
solo penaliza la volatilidad **negativa** (las caídas), no las subidas fuertes.

### Max drawdown (máxima caída)
La **peor racha** desde un pico hasta un valle. En small-cap, un −25/−30% es normal;
lo importante es recuperarse.

### Calibración de confianza
Comprueba si la confianza del sistema es honesta: si dice "70% de confianza",
¿acierta ~70% de las veces? Si no, está sobre/infra-confiado.

### Entrada ejecutable (executable entry)
El precio al que **realmente** podrías comprar. El sistema decide antes de que
abra el mercado (07:00), así que el primer precio comprable es la **apertura de
la sesión siguiente**, no el cierre de ayer. Medir desde el cierre previo
"regalaría" el salto de apertura (donde se concentra el movimiento de los
catalyst plays) e inflaría los resultados. Por eso el backtester mide desde ahí.

### Shadow-tracking (seguimiento en la sombra)
El sistema mide el retorno **de TODOS los activos que analizó**, no solo de los
3-4 picks finales. Sirve para dos cosas: (1) aprender qué agente predice bien
con mucha más muestra y sin sesgo (si solo miras los elegidos, ya los filtró el
propio selector), y (2) responder la pregunta clave de abajo.

### Valor de la selección (selection value)
Compara tres retornos medios: **todos** los analizados, el **top por composite**
(selección mecánica, sin el LLM de síntesis), y los **picks finales** (Opus +
crítico). Si los picks finales no baten al top-composite de forma persistente,
significa que la capa cara de síntesis no está añadiendo valor de selección —
mejor saberlo pronto para simplificar y ahorrar.

### Scorecard del crítico
Mide si el crítico adversarial acierta: compara el retorno de lo que marcó
**keep** vs **trim** vs **veto**. Si los "veto" NO rinden peor que los "keep",
el crítico no está aportando; si rinden mucho peor, funciona y se le puede dar
más poder de decisión.

---

## 8. Chuleta rápida (lo mínimo para leer un pick)

| Ves esto | Significa | Lo bueno es |
|---|---|---|
| Composite 7,1/10 🟢 | Nota global | ≥6,5 |
| Confianza 60% | Convicción | más alta = más tamaño |
| Asimetría 3:1 | Ganas 3 por cada 1 arriesgado | ≥2,5 |
| Objetivo +55% | Dónde vender | — |
| Stop −21% | Dónde cortar pérdidas | anclado a volatilidad |
| Tamaño 0,6% | % de tu capital | ≤5%, igual riesgo en todos |
| Crítico: ✂️ trim | 2ª opinión bajó el tamaño | señal de cautela |

> **No es asesoramiento financiero.** Este glosario explica los términos del sistema;
> las decisiones de inversión y su riesgo son tuyas.

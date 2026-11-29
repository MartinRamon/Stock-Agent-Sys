"""
Capa de gestion de riesgo DETERMINISTA (Block C) -- Python puro, sin LLM.

Inspirada en la risk-management layer de TauricResearch/TradingAgents: un gate
FINAL que valida el portafolio que propuso el SynthesisAgent (Opus) contra reglas
duras y AJUSTA lo que el LLM se haya saltado. Asi la persistencia (TopPick ->
backtester) y el informe reflejan SIEMPRE numeros dentro de limites, en vez de
confiar en que el LLM respeto su propio prompt.

Las reglas ya estaban en el prompt de synthesis; aqui se ENFORZAN:
  1. stop-loss dentro del rango permitido (negativo, ej. -25..-15).
  2. target con suelo minimo (no upsides miserables) y techo de cordura.
  3. asymmetry_ratio RECALCULADO = target / |stop| (ignora el self-report del LLM).
  4. position size cap por confianza/asimetria (5% solo conf>0.85 & asym>4; etc.).
  5. descarte de picks con asymmetry < minimo (la regla nuclear del scout).
  6. cap de exposicion por SECTOR (solo stocks con sector real; crypto se excluye).
  7. cap de exposicion BRUTA del portafolio.

Todo es configurable desde config['risk'] del watchlist; los defaults replican
las reglas duras del prompt de synthesis.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Defaults: replican las REGLAS DURAS del prompt de synthesis_agent.
_DEF_STOP_RANGE = (-25.0, -15.0)   # (mas ancho permitido, mas ajustado permitido)
_DEF_TARGET_FLOOR = 20.0
_DEF_TARGET_CEIL = 200.0           # solo guarda contra outputs absurdos del LLM
_DEF_MAX_POSITION = 5.0
_DEF_MIN_ASYMMETRY = 2.5
_DEF_MAX_SECTOR = 40.0
_DEF_MAX_GROSS = 100.0             # sanity guard; rara vez actua (12 picks x 5% = 60%)

# Sizing DETERMINISTA por riesgo (produccion 2026-07). El LLM deja de decidir
# cuanto se apuesta: cada pick arriesga el MISMO % de capital (fixed-fractional)
# y el stop se ancla a la volatilidad real del activo (ATR), no a la narrativa.
# La confidence del LLM y su size sugerido solo pueden REDUCIR, nunca ampliar.
# risk_per_trade_pct <= 0 desactiva el sizing por riesgo (comportamiento legacy).
_DEF_RISK_PER_TRADE = 0.30         # % del capital arriesgado por operacion
_DEF_ATR_STOP_MULT = 3.0           # stop = -mult * ATR%, clampeado al rango de stops
_DEF_TRIM_FACTOR = 0.5             # factor aplicado al size si el critico dice "trim"
_DEF_EARNINGS_BINARY_TRIM = 0.5    # reduccion de size ante earnings inminentes (0..5d)
_DEF_RISK_OFF_MAX_GROSS = 25.0     # cap de exposicion bruta cuando IWM/VIX = risk_off
_DEF_ATR_TARGET_MULTIPLES = {"days": 6.0, "weeks": 12.0, "months": 20.0}

# Catalizadores negativos DUROS que vetan un pick long-only (Lopez-Lira & Tang:
# el drift de noticias negativas es mas fuerte y persistente en small caps).
# Solo vetan si el SentimentAgent los reporta CONFIRMADOS con titular citado.
_HARD_NEGATIVE_EVENTS = {
    "dilution", "secondary_offering", "going_concern", "sec_investigation",
    "guidance_cut", "delisting", "fraud", "bankruptcy",
}


def has_confirmed_hard_negative(
    analysis: dict,
    veto_types: Optional[set] = None,
) -> Optional[str]:
    """
    Devuelve el motivo string si `analysis` tiene un evento negativo duro
    CONFIRMADO con titular citado, o None en caso contrario.
    Reutilizado por el embudo 2-etapas, la poda de sintesis y el veto de riesgo.
    """
    if not isinstance(analysis, dict):
        return None
    veto_types = veto_types or _HARD_NEGATIVE_EVENTS
    sent = analysis.get("sentiment_data") or {}
    if not isinstance(sent, dict):
        return None
    for ev in (sent.get("hard_negative_events") or []):
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or "").strip().lower().replace(" ", "_")
        evidence = str(ev.get("evidence") or "").strip()
        if ev.get("confirmed") and evidence and ev_type in veto_types:
            return f"{ev_type}: {evidence[:120]}"
    # R4: filings criticos SEC 8-K (Item 3.01 delisting / Item 4.02 restatement)
    sec_filings = analysis.get("sec_filings") or {}
    if isinstance(sec_filings, dict):
        for flag in (sec_filings.get("critical_8k_flags") or []):
            f_str = str(flag)
            if "3.01" in f_str or "4.02" in f_str:
                return f"sec_critical_8k: {f_str[:120]}"
    return None


def hydrate_picks_from_analyses(picks: list[dict], analyses: list[dict]) -> list[dict]:
    """
    Rellena in-place los campos deterministas que SynthesisAgent ya no necesita
    repetir en su JSON de salida (ahorra tokens de output y evita alucinaciones):
    asset_type, name, composite_score y sub-scores.
    """
    by_ticker = {a.get("ticker"): a for a in analyses if isinstance(a, dict)}
    for p in picks:
        if not isinstance(p, dict):
            continue
        a = by_ticker.get(p.get("ticker"))
        if not a:
            continue
        p.setdefault("asset_type", a.get("asset_type", "stock"))
        if not p.get("name") and a.get("name"):
            p["name"] = a["name"]
        if p.get("composite_score") is None and a.get("composite_score") is not None:
            p["composite_score"] = a["composite_score"]
        for field in ("technical_score", "fundamental_score", "sentiment_score"):
            if p.get(field) is None and a.get(field) is not None:
                p[field] = a[field]
    return picks


def _to_float(x) -> Optional[float]:
    try:
        return float(x) if x is not None else None
    except (TypeError, ValueError):
        return None


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _sizing_cap(confidence, asymmetry, hard_max: float) -> float:
    """Cap de position size por confianza/asimetria (regla 5 del synthesis)."""
    c = _to_float(confidence) or 0.0
    a = _to_float(asymmetry) or 0.0
    if c > 0.85 and a > 4:
        return hard_max               # hasta el maximo (5%)
    if c >= 0.70:
        return min(4.0, hard_max)
    return min(2.0, hard_max)         # especulativo (conf < 0.70)


def _read_cfg(risk_cfg: dict) -> dict:
    stop_lo, stop_hi = _DEF_STOP_RANGE
    cfg_stop = risk_cfg.get("default_stop_pct")
    if isinstance(cfg_stop, (list, tuple)) and len(cfg_stop) == 2:
        stop_lo, stop_hi = float(min(cfg_stop)), float(max(cfg_stop))

    target_floor = _DEF_TARGET_FLOOR
    cfg_target = risk_cfg.get("default_target_pct")
    if isinstance(cfg_target, (list, tuple)) and len(cfg_target) == 2:
        target_floor = float(min(cfg_target))

    return {
        "stop_lo": stop_lo,
        "stop_hi": stop_hi,
        "target_floor": target_floor,
        "target_ceil": float(risk_cfg.get("max_target_pct", _DEF_TARGET_CEIL)),
        "hard_max": float(risk_cfg.get("max_position_size_pct", _DEF_MAX_POSITION)),
        "min_position": float(risk_cfg.get("min_position_size_pct", 0.0)),
        "min_asym": float(risk_cfg.get("min_asymmetry_ratio", _DEF_MIN_ASYMMETRY)),
        "max_sector": float(risk_cfg.get("max_sector_exposure_pct", _DEF_MAX_SECTOR)),
        "max_gross": float(risk_cfg.get("max_gross_exposure_pct", _DEF_MAX_GROSS)),
        "risk_per_trade": float(risk_cfg.get("risk_per_trade_pct", _DEF_RISK_PER_TRADE)),
        "atr_stop_mult": float(risk_cfg.get("atr_stop_multiple", _DEF_ATR_STOP_MULT)),
        "trim_factor": float(risk_cfg.get("critique_trim_factor", _DEF_TRIM_FACTOR)),
        "earnings_binary_trim": float(
            risk_cfg.get("earnings_binary_trim_factor", _DEF_EARNINGS_BINARY_TRIM)
        ),
        "risk_off_max_gross": float(
            risk_cfg.get("risk_off_max_gross_pct", _DEF_RISK_OFF_MAX_GROSS)
        ),
        "atr_target_cap_enabled": bool(risk_cfg.get("atr_target_cap_enabled", True)),
        "atr_target_multiples": dict(
            _DEF_ATR_TARGET_MULTIPLES,
            **(risk_cfg.get("atr_target_multiples") or {}),
        ),
    }


def enforce_pick_integrity(
    picks: list[dict],
    analyses: list[dict],
    min_composite: float = 5.0,
) -> tuple[list[dict], list[str]]:
    """
    Gate de INTEGRIDAD determinista previo al sizing: enforcea las reglas duras
    del prompt de synthesis que dependen de DATOS y no de juicio del LLM
    ("NO inventes tickers" y la regla 7: nada con _error o composite < 5).
    Antes solo vivian en el prompt; si Opus las ignoraba, el pick contaminaba
    el informe y el backtester.

      - Descarta picks cuyo ticker no este entre los analyses del run
        (ticker alucinado: no hay precio ni analisis que lo respalde).
      - Descarta picks cuyo analysis tenga _error (all_agents_failed).
      - Descarta picks con composite DETERMINISTA < min_composite.
      - Sobreescribe composite_score con el valor determinista del pipeline
        (el LLM solo debe copiarlo; si lo altero, aqui se corrige).

    La confidence del pick NO se toca: es el juicio propio de synthesis y se
    audita aparte en la calibracion.
    """
    by_ticker = {a.get("ticker"): a for a in analyses if isinstance(a, dict)}
    kept: list[dict] = []
    adjustments: list[str] = []
    for p in picks:
        t = p.get("ticker", "?")
        a = by_ticker.get(t)
        if a is None:
            adjustments.append(f"{t}: DESCARTADO (ticker no analizado en este run)")
            continue
        if a.get("_error"):
            adjustments.append(f"{t}: DESCARTADO (analysis con _error: {a['_error']})")
            continue
        comp = _to_float(a.get("composite_score"))
        if comp is None or comp < min_composite:
            adjustments.append(
                f"{t}: DESCARTADO (composite determinista {comp} < {min_composite})"
            )
            continue
        if _to_float(p.get("composite_score")) != comp:
            adjustments.append(
                f"{t}: composite_score {p.get('composite_score')} -> {comp} (valor determinista)"
            )
            p["composite_score"] = comp
        kept.append(p)
    return kept, adjustments


def enforce_hard_negative_veto(
    picks: list[dict],
    analyses: list[dict],
    veto_types: Optional[set] = None,
) -> tuple[list[dict], list[str]]:
    """
    Veto DETERMINISTA por catalizadores negativos duros (Idea 3, produccion
    2026-07). Long-only en small caps: la evidencia mas robusta del uso de LLMs
    sobre noticias es el drift NEGATIVO (Lopez-Lira & Tang), asi que se usa
    como filtro de exclusion, nunca como fuente de picks.

    Lee `sentiment_data.hard_negative_events` del analysis de cada pick:
    entradas {type, evidence, confirmed}. Un pick se descarta SOLO si el evento
    esta CONFIRMADO (no rumor), trae evidencia citada (titular) y su type esta
    en la lista cerrada. Aplicacion asimetrica: este gate solo quita picks.
    """
    veto_types = veto_types or _HARD_NEGATIVE_EVENTS
    by_ticker = {a.get("ticker"): a for a in analyses if isinstance(a, dict)}
    kept: list[dict] = []
    adjustments: list[str] = []
    for p in picks:
        t = p.get("ticker", "?")
        a = by_ticker.get(t)
        veto_reason = has_confirmed_hard_negative(a, veto_types=veto_types) if a else None
        if veto_reason:
            adjustments.append(f"{t}: VETADO (negativo duro confirmado -- {veto_reason})")
            continue
        kept.append(p)
    return kept, adjustments


def apply_critique(
    picks: list[dict],
    verdicts: list[dict],
) -> tuple[list[dict], list[str]]:
    """
    Aplica los veredictos del critico adversarial (Idea 1) de forma ASIMETRICA:
    el critico solo puede degradar (veto -> fuera; trim -> se marca y el sizing
    de apply_risk_management reduce el size por trim_factor), nunca subir un
    pick ni anadir tickers. Veredicto desconocido o ausente => keep.
    """
    by_ticker: dict = {}
    for v in verdicts or []:
        if isinstance(v, dict) and v.get("ticker"):
            by_ticker[str(v["ticker"]).upper()] = v

    kept: list[dict] = []
    adjustments: list[str] = []
    for p in picks:
        t = str(p.get("ticker", "?"))
        v = by_ticker.get(t.upper())
        verdict = str((v or {}).get("verdict") or "keep").strip().lower()
        reason = str((v or {}).get("reason") or (v or {}).get("premortem") or "")[:160]
        if verdict == "veto":
            adjustments.append(f"{t}: VETADO por el critico ({reason})")
            continue
        if verdict == "trim":
            p["_critique"] = "trim"
            adjustments.append(f"{t}: TRIM del critico ({reason})")
        kept.append(p)
    return kept, adjustments


def apply_risk_management(
    picks: list[dict],
    sector_map: dict,
    risk_cfg: dict,
    atr_map: Optional[dict] = None,
    catalysts_map: Optional[dict] = None,
    market_regime: Optional[dict] = None,
    sec_filings_map: Optional[dict] = None,
) -> tuple[list[dict], list[str]]:
    """
    Valida/ajusta in place los `picks` (top_picks de synthesis) y devuelve
    (picks_validos, adjustments).
      - Stop anclado a ATR (-k*ATR%), clampeado a default_stop_pct.
      - Target acotado a techo de volatilidad realista por horizonte (k*ATR%).
      - Size por riesgo fijo + reduccion por trim del critico, riesgo binario
        de earnings inminentes (0..5d) y ofertas activas SEC 424B5 (R4).
      - Cap de exposicion bruta adaptado al regimen cuantitativo (risk_off_stress
        25%, vol_inflection / selective_high_rates 35%).
    """
    if not picks:
        return [], []

    c = _read_cfg(risk_cfg)
    atr_map = atr_map or {}
    catalysts_map = catalysts_map or {}
    sec_filings_map = sec_filings_map or {}
    adjustments: list[str] = []
    kept: list[dict] = []

    # --- Fase 1: stop por ATR + sizing por riesgo + asimetria + descarte ---
    for p in picks:
        t = p.get("ticker", "?")
        target = _to_float(p.get("suggested_target_pct"))
        stop = _to_float(p.get("suggested_stoploss_pct"))
        llm_size = _to_float(p.get("suggested_position_size_pct"))

        # Stop anclado a volatilidad (ATR) cuando hay dato; si no, legacy.
        atr_pct = _to_float(atr_map.get(t))
        if atr_pct and atr_pct > 0:
            atr_stop = _clamp(-c["atr_stop_mult"] * atr_pct, c["stop_lo"], c["stop_hi"])
            atr_stop = round(atr_stop, 1)
            if stop is None:
                adjustments.append(
                    f"{t}: stop {atr_stop}% ({c['atr_stop_mult']:g}x ATR {atr_pct:.1f}%)"
                )
            elif abs(atr_stop - stop) > 0.05:
                adjustments.append(
                    f"{t}: stop {stop}% -> {atr_stop}% "
                    f"({c['atr_stop_mult']:g}x ATR {atr_pct:.1f}%)"
                )
            stop = atr_stop
        elif stop is None or stop >= 0:
            adjustments.append(f"{t}: stop determinista por defecto -> {c['stop_hi']}%")
            stop = c["stop_hi"]
        else:
            cl = _clamp(stop, c["stop_lo"], c["stop_hi"])
            if cl != stop:
                adjustments.append(
                    f"{t}: stop {stop}% -> {cl}% (rango {c['stop_lo']}..{c['stop_hi']})"
                )
                stop = cl

        if target is None or target <= 0:
            adjustments.append(f"{t}: target ausente/invalido -> {c['target_floor']}%")
            target = c["target_floor"]
        else:
            cl = _clamp(target, c["target_floor"], c["target_ceil"])
            if cl != target:
                adjustments.append(f"{t}: target {target}% -> {cl}%")
                target = cl

        # P7: techo de volatilidad realista para el target segun horizonte.
        # Evita que un target inflado por el LLM en un valor tranquilo burle el
        # filtro de asimetria >= 2.5 con objetivos estadisticamente irreales.
        if atr_pct and atr_pct > 0 and c["atr_target_cap_enabled"]:
            horizon = str(p.get("time_horizon") or "weeks").strip().lower()
            k_target = float(c["atr_target_multiples"].get(horizon, 12.0))
            vol_target_ceil = round(min(c["target_ceil"], k_target * atr_pct), 1)
            if target > vol_target_ceil:
                adjustments.append(
                    f"{t}: target {target}% -> {vol_target_ceil}% "
                    f"(techo {k_target:g}x ATR {atr_pct:.1f}% para horizonte {horizon})"
                )
                target = vol_target_ceil

        asym = round(target / abs(stop), 2) if stop else 0.0
        llm_asym = _to_float(p.get("asymmetry_ratio"))
        if llm_asym is not None and asym != llm_asym:
            adjustments.append(
                f"{t}: asymmetry {p.get('asymmetry_ratio')} -> {asym} (recalc target/|stop|)"
            )

        # Sizing: riesgo fijo por operacion; LLM/confianza solo reducen.
        cap = _sizing_cap(p.get("confidence"), asym, c["hard_max"])
        if c["risk_per_trade"] > 0:
            risk_size = round(c["risk_per_trade"] / (abs(stop) / 100.0), 2)
            candidates = [risk_size, cap, c["hard_max"]]
            if llm_size is not None and llm_size > 0:
                candidates.append(llm_size)
            size = min(candidates)
            if llm_size is None:
                adjustments.append(
                    f"{t}: position size {size}% "
                    f"(riesgo fijo {c['risk_per_trade']:g}% / stop {abs(stop):g}%)"
                )
            elif size != llm_size:
                adjustments.append(
                    f"{t}: position size {llm_size}% -> {size}% "
                    f"(riesgo fijo {c['risk_per_trade']:g}% / stop {abs(stop):g}%)"
                )
        else:
            # Legacy: size del LLM capado por confianza/asimetria.
            size = llm_size
            if size is None or size <= 0:
                adjustments.append(f"{t}: position size ausente -> {cap}%")
                size = cap
            elif size > cap:
                adjustments.append(
                    f"{t}: position size {size}% -> {cap}% (cap por confianza/asimetria)"
                )
                size = cap

        # Veredicto "trim" del critico adversarial: reduce, nunca amplia.
        if p.get("_critique") == "trim":
            trimmed = round(size * c["trim_factor"], 2)
            adjustments.append(
                f"{t}: position size {size}% -> {trimmed}% (trim del critico x{c['trim_factor']:g})"
            )
            size = trimmed

        # P3: riesgo binario por earnings inminentes (0..5d antes del reporte).
        cat_info = catalysts_map.get(t) or {}
        if cat_info.get("binary_earnings_risk") and 0 < c["earnings_binary_trim"] < 1.0:
            days_to = (cat_info.get("earnings") or {}).get("days_to")
            trimmed = round(size * c["earnings_binary_trim"], 2)
            adjustments.append(
                f"{t}: position size {size}% -> {trimmed}% "
                f"(earnings inminentes en {days_to}d: riesgo binario de gap x{c['earnings_binary_trim']:g})"
            )
            size = trimmed

        # R4: oferta activa SEC 424B5/424B4 en ultimos 21d (riesgo de dilucion ATM/shelf).
        sec_info = sec_filings_map.get(t) or {}
        if sec_info.get("active_offering_424b5"):
            trimmed = round(size * 0.5, 2)
            adjustments.append(
                f"{t}: position size {size}% -> {trimmed}% (SEC 424B5 reciente: riesgo de dilucion x0.5)"
            )
            size = trimmed

        p["suggested_target_pct"] = round(target, 1)
        p["suggested_stoploss_pct"] = round(stop, 1)
        p["suggested_position_size_pct"] = round(size, 2)
        p["asymmetry_ratio"] = asym

        if asym < c["min_asym"]:
            adjustments.append(f"{t}: DESCARTADO (asymmetry {asym} < {c['min_asym']})")
            continue
        if c["min_position"] > 0 and p["suggested_position_size_pct"] < c["min_position"]:
            adjustments.append(
                f"{t}: DESCARTADO (position size {p['suggested_position_size_pct']}% "
                f"< minimo operable {c['min_position']}%)"
            )
            continue
        kept.append(p)

    # --- Fase 2: cap de exposicion sectorial (solo sectores reales) ---
    def _sector_of(p: dict) -> Optional[str]:
        s = (sector_map.get(p.get("ticker")) or "").strip()
        return s if s and s.lower() != "unknown" else None

    def _sector_weights() -> dict[str, float]:
        out: dict[str, float] = {}
        for p in kept:
            s = _sector_of(p)
            if s:
                out[s] = out.get(s, 0.0) + p["suggested_position_size_pct"]
        return out

    orig_sector_weight = _sector_weights()
    max_frac = c["max_sector"] / 100.0
    # Iteramos: escalar un sector reduce el bruto y puede reactivar el cap en otro.
    # Factibilidad matematica: con K sectores activos, es imposible que todos
    # pesen <= max_frac si K * max_frac < fraccion_sectorial (p.ej. 2 sectores
    # con cap 40% sumarian 80% < 100%, haciendo divergir el bucle hacia 0.00%).
    # En ese caso el cap efectivo pasa a ser el equilibrio 1/K (50% con 2 sectores).
    for _ in range(10):
        gross = sum(p["suggested_position_size_pct"] for p in kept)
        if gross <= 0:
            break
        weights = _sector_weights()
        if len(weights) <= 1:
            break
        sector_share = sum(weights.values()) / gross
        eff_max_frac = max(max_frac, (sector_share / len(weights)) + 1e-6)
        if eff_max_frac >= 1.0 - 1e-9:
            break
        over = {s: w for s, w in weights.items() if w > eff_max_frac * gross + 1e-9}
        if not over:
            break
        for s, s_weight in over.items():
            rest = gross - s_weight
            if rest <= 0:
                continue
            factor = (eff_max_frac / (1.0 - eff_max_frac)) * rest / s_weight
            if factor >= 1.0:
                continue
            for p in kept:
                if _sector_of(p) == s:
                    p["suggested_position_size_pct"] = round(
                        p["suggested_position_size_pct"] * factor, 2
                    )

    for s, ow in orig_sector_weight.items():
        nw = sum(p["suggested_position_size_pct"] for p in kept if _sector_of(p) == s)
        if abs(nw - ow) > 1e-6:
            adjustments.append(
                f"sector '{s}': {round(ow, 1)}% -> {round(nw, 1)}% "
                f"(cap {c['max_sector']}% del bruto)"
            )

    # --- Fase 3: cap de exposicion bruta adaptado al regimen cuantitativo ---
    eff_max_gross = c["max_gross"]
    detailed_reg = (market_regime or {}).get("detailed_regime")
    is_risk_off = (market_regime or {}).get("quantitative_regime") == "risk_off" or detailed_reg == "risk_off_stress"
    is_cautious = detailed_reg in ("vol_inflection", "selective_high_rates")
    if is_risk_off and c["risk_off_max_gross"] < eff_max_gross:
        eff_max_gross = c["risk_off_max_gross"]
    elif is_cautious and 35.0 < eff_max_gross:
        eff_max_gross = 35.0
    gross = sum(p["suggested_position_size_pct"] for p in kept)
    if gross > eff_max_gross and gross > 0:
        factor = eff_max_gross / gross
        for p in kept:
            p["suggested_position_size_pct"] = round(
                p["suggested_position_size_pct"] * factor, 2
            )
        reason = f"regimen {detailed_reg or 'risk_off'}" if (is_risk_off or is_cautious) else "exposicion bruta"
        adjustments.append(
            f"exposicion bruta {round(gross, 1)}% > {eff_max_gross}% "
            f"({reason}) -> escalado x{round(factor, 2)}"
        )

    return kept, adjustments


def compute_sector_exposure(picks: list[dict], sector_map: dict) -> dict:
    """% del bruto asignado por sector, a partir de las position sizes finales."""
    gross = sum(_to_float(p.get("suggested_position_size_pct")) or 0.0 for p in picks)
    if gross <= 0:
        return {}
    out: dict[str, float] = {}
    for p in picks:
        s = sector_map.get(p.get("ticker")) or "Unknown"
        w = _to_float(p.get("suggested_position_size_pct")) or 0.0
        out[s] = out.get(s, 0.0) + w
    return {s: round(w / gross * 100, 1) for s, w in out.items()}

"""
Informe HTML visual del run (Ajuste 2, produccion 2026-07).

Genera un .html autocontenido (CSS inline, sin dependencias ni JS) pensado para
que un usuario NO experto entienda de un vistazo QUE se ha elegido y POR QUE:
tarjetas por pick, semaforos de color en los scores, tesis en lenguaje llano,
el veredicto del critico y los ajustes de la capa de riesgo.

Los terminos (composite, asimetria, ATR, squeeze...) estan explicados en
GLOSARIO.md; el informe enlaza a el.
"""
from __future__ import annotations

import html
from datetime import datetime
from typing import Optional

_CSS = """
* { box-sizing: border-box; }
body { margin:0; background:#0f1420; color:#e6e9ef; font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; line-height:1.5; }
.wrap { max-width: 980px; margin: 0 auto; padding: 28px 20px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 34px 0 12px; border-bottom:1px solid #263043; padding-bottom:6px; }
.sub { color:#93a0b5; font-size:13px; margin-bottom:20px; }
.regime { display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }
.regime.risk_on { background:#123524; color:#4ade80; }
.regime.risk_off { background:#3a1620; color:#f87171; }
.regime.mixed { background:#33291a; color:#fbbf24; }
.intro { background:#161d2c; border:1px solid #263043; border-radius:12px; padding:16px 18px; font-size:14px; }
.intro b { color:#fff; }
.intro a { color:#7dd3fc; }
.ctx { background:#141a27; border-left:3px solid #3b82f6; padding:12px 16px; border-radius:0 8px 8px 0; margin:10px 0 4px; }
.card { background:#161d2c; border:1px solid #263043; border-radius:14px; padding:18px 20px; margin:16px 0; }
.card-head { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
.rank { background:#1f2a3d; color:#7dd3fc; font-weight:700; width:34px; height:34px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-size:15px; }
.tk { font-size:21px; font-weight:700; letter-spacing:.3px; }
.name { color:#93a0b5; font-size:13px; }
.badge { padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.4px; }
.b-stock { background:#1e293b; color:#93c5fd; }
.b-strong_buy { background:#0f3d28; color:#4ade80; }
.b-buy { background:#12352c; color:#5eead4; }
.b-hold { background:#2b2b2b; color:#cbd5e1; }
.b-keep { background:#0f3d28; color:#4ade80; }
.b-trim { background:#3a2c12; color:#fbbf24; }
.b-new { background:#12351f; color:#4ade80; }
.b-follow { background:#3a2c12; color:#fbbf24; }
.followup { background:#1c1710; border-left:3px solid #fbbf24; padding:8px 12px; border-radius:0 8px 8px 0; font-size:13px; margin-top:10px; }
.followup b { color:#fbbf24; }
table.watch { width:100%; border-collapse:collapse; font-size:13px; margin:8px 0; }
table.watch th, table.watch td { text-align:left; padding:7px 9px; border-bottom:1px solid #263043; }
table.watch th { color:#8b97ad; font-size:11px; text-transform:uppercase; letter-spacing:.4px; }
.thesis { font-size:15px; color:#f1f5f9; margin:14px 0 6px; }
.metrics { display:flex; gap:10px; flex-wrap:wrap; margin:14px 0; }
.metric { flex:1; min-width:120px; background:#111827; border:1px solid #263043; border-radius:10px; padding:10px 12px; }
.metric .k { font-size:11px; color:#8b97ad; text-transform:uppercase; letter-spacing:.4px; }
.metric .v { font-size:19px; font-weight:700; margin-top:2px; }
.trade { display:flex; gap:10px; flex-wrap:wrap; margin:12px 0; }
.leg { flex:1; min-width:110px; text-align:center; border-radius:10px; padding:10px; font-weight:700; }
.leg small { display:block; font-weight:500; font-size:11px; opacity:.8; margin-bottom:2px; }
.leg.entry { background:#1e293b; color:#cbd5e1; }
.leg.target { background:#0f3d28; color:#4ade80; }
.leg.stop { background:#3a1620; color:#f87171; }
.bars { margin:12px 0; }
.barrow { display:flex; align-items:center; gap:10px; margin:5px 0; font-size:13px; }
.barrow .lbl { width:110px; color:#93a0b5; }
.track { flex:1; height:9px; background:#1f2a3d; border-radius:999px; overflow:hidden; }
.fill { height:100%; border-radius:999px; }
.barrow .num { width:44px; text-align:right; font-variant-numeric:tabular-nums; }
.chips { margin:8px 0; }
.chip { display:inline-block; background:#1a2436; color:#a5b4cf; border:1px solid #2b3852; border-radius:999px; padding:3px 10px; font-size:12px; margin:3px 4px 0 0; }
.risk { background:#241318; border-left:3px solid #ef4444; padding:8px 12px; border-radius:0 8px 8px 0; font-size:13px; margin-top:10px; }
.risk b { color:#fca5a5; }
.critic { background:#1c1710; border-left:3px solid #f59e0b; padding:8px 12px; border-radius:0 8px 8px 0; font-size:13px; margin-top:8px; }
.meta { color:#8b97ad; font-size:12px; margin-top:10px; }
.adjlist, .avoidlist { font-size:13px; color:#c7d0e0; }
.adjlist li, .avoidlist li { margin:3px 0; }
.foot { margin-top:34px; padding-top:14px; border-top:1px solid #263043; color:#8b97ad; font-size:12px; }
.foot a { color:#7dd3fc; }
.sector { display:flex; align-items:center; gap:10px; margin:5px 0; font-size:13px; }
.sector .lbl { width:150px; }
"""


def _esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _score_color(v: Optional[float]) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "#64748b"
    if v >= 8.5:
        return "#22c55e"
    if v >= 6.5:
        return "#4ade80"
    if v >= 4.0:
        return "#fbbf24"
    return "#f87171"


def _score_bar(label: str, value: Optional[float]) -> str:
    try:
        pct = max(0.0, min(10.0, float(value))) * 10
        num = f"{float(value):.1f}"
    except (TypeError, ValueError):
        pct, num = 0, "N/A"
    color = _score_color(value)
    return (
        f'<div class="barrow"><span class="lbl">{_esc(label)}</span>'
        f'<span class="track"><span class="fill" style="width:{pct:.0f}%;background:{color}"></span></span>'
        f'<span class="num">{num}</span></div>'
    )


def _pick_card(p: dict, critic_by_ticker: dict) -> str:
    tk = str(p.get("ticker", "?")).upper()
    atype = p.get("asset_type", "stock")
    rec = str(p.get("recommendation", "hold")).lower()
    conf = int((p.get("confidence") or 0) * 100)
    comp = p.get("composite_score")
    asym = p.get("asymmetry_ratio", "?")
    size = p.get("suggested_position_size_pct", "?")
    target = p.get("suggested_target_pct")
    stop = p.get("suggested_stoploss_pct")
    setup = p.get("setup_type", "n/a")
    horizon = p.get("time_horizon", "N/A")

    catalysts = p.get("key_catalysts") or []
    chips = "".join(f'<span class="chip">{_esc(c)}</span>' for c in catalysts) or \
        '<span class="chip">sin catalizadores destacados</span>'

    comp_str = f"{float(comp):.1f}/10" if isinstance(comp, (int, float)) else "N/A"
    comp_color = _score_color(comp)

    critic = critic_by_ticker.get(tk.upper())
    critic_html = ""
    if critic:
        verdict = str(critic.get("verdict", "keep")).lower()
        reason = critic.get("reason") or critic.get("premortem") or ""
        vlabel = {"keep": "Validado", "trim": "Reducido (trim)"}.get(verdict, verdict)
        if verdict in ("keep", "trim"):
            critic_html = (
                f'<div class="critic"><b>Crítico (2ª opinión): {_esc(vlabel)}</b> — {_esc(reason)}</div>'
            )

    # Seguimiento entre runs: banner con la evolucion del score y la guia.
    fu = p.get("_followup")
    if fu:
        state_badge = '<span class="badge b-follow">🔄 seguimiento</span>'
        delta = fu.get("delta")
        delta_str = f"{delta:+}" if isinstance(delta, (int, float)) else "N/A"
        followup_html = (
            f'<div class="followup"><b>Ya señalado el {_esc(fu.get("prev_date"))}</b> '
            f'(composite {_esc(fu.get("prev_composite"))} → {_esc(p.get("composite_score"))}, '
            f'Δ{_esc(delta_str)}). <b>Guía:</b> {_esc(fu.get("guidance"))}</div>'
        )
    else:
        state_badge = '<span class="badge b-new">🆕 nueva</span>'
        followup_html = ""

    return f"""
    <div class="card">
      <div class="card-head">
        <span class="rank">#{_esc(p.get('rank', '?'))}</span>
        <span class="tk">{_esc(tk)}</span>
        <span class="name">{_esc(p.get('name', ''))}</span>
        <span class="badge b-{_esc(atype)}">{_esc(atype)}</span>
        <span class="badge b-{_esc(rec)}">{_esc(rec.replace('_',' '))}</span>
        {state_badge}
      </div>

      <div class="thesis">{_esc(p.get('thesis') or p.get('entry_rationale') or 'N/A')}</div>
      {followup_html}

      <div class="metrics">
        <div class="metric"><div class="k">Composite</div><div class="v" style="color:{comp_color}">{comp_str}</div></div>
        <div class="metric"><div class="k">Confianza</div><div class="v">{conf}%</div></div>
        <div class="metric"><div class="k">Asimetría</div><div class="v">{_esc(asym)} : 1</div></div>
        <div class="metric"><div class="k">Tamaño posición</div><div class="v">{_esc(size)}%</div></div>
      </div>

      <div class="trade">
        <div class="leg entry"><small>Entrada</small>—</div>
        <div class="leg target"><small>Objetivo</small>+{_esc(target)}%</div>
        <div class="leg stop"><small>Stop (salida)</small>{_esc(stop)}%</div>
      </div>

      <div class="bars">
        {_score_bar('Técnico', p.get('technical_score'))}
        {_score_bar('Fundamental', p.get('fundamental_score'))}
        {_score_bar('Sentimiento', p.get('sentiment_score'))}
      </div>

      <div><b>¿Por qué ahora?</b> {_esc(p.get('entry_rationale') or 'N/A')}</div>
      <div class="chips"><b>Catalizadores:</b> {chips}</div>
      <div class="risk"><b>Riesgo principal:</b> {_esc(p.get('main_risk') or 'N/A')}</div>
      {critic_html}
      <div class="meta">Setup: {_esc(setup)} · Horizonte: {_esc(horizon)}</div>
    </div>
    """


def render_html(synthesis: dict, run_id: str) -> str:
    picks = synthesis.get("top_picks") or []
    regime = str(synthesis.get("macro_regime", "mixed"))
    now = datetime.now().strftime("%d/%m/%Y %H:%M")

    critic_by_ticker: dict = {}
    crit = synthesis.get("_critique") or {}
    for v in (crit.get("verdicts") or []):
        if isinstance(v, dict) and v.get("ticker"):
            critic_by_ticker[str(v["ticker"]).upper()] = v

    # Secciones: nuevas ideas vs seguimiento de senales previas.
    new_picks = [p for p in picks if not p.get("_followup")]
    repeat_picks = [p for p in picks if p.get("_followup")]

    new_cards = "".join(_pick_card(p, critic_by_ticker) for p in new_picks) or \
        '<p class="sub">Ninguna: todas las ideas de hoy son continuación de señales previas.</p>'
    cards = f'<h2>🆕 Nuevas ideas ({len(new_picks)})</h2>{new_cards}'
    if repeat_picks:
        rep_cards = "".join(_pick_card(p, critic_by_ticker) for p in repeat_picks)
        cards += (
            f'<h2>🔄 Seguimiento de ideas previas ({len(repeat_picks)})</h2>'
            '<p class="sub">Ya señaladas en runs anteriores. Si ya tienes posición, '
            'usa la guía: no dupliques la compra por inercia.</p>'
            f'{rep_cards}'
        )
    if not picks:
        cards = '<p class="sub">No hubo picks que superasen los filtros de riesgo en este run.</p>'

    # Ideas previas que hoy NO estan en el top: senal de mantenimiento/salida.
    watch = synthesis.get("_followup_watch") or []
    watch_html = ""
    if watch:
        rows = "".join(
            f"<tr><td><b>{_esc(w.get('ticker'))}</b></td><td>{_esc(w.get('prev_date'))}</td>"
            f"<td>{_esc(w.get('prev_composite'))}</td><td>{_esc(w.get('status'))}</td>"
            f"<td>{_esc(w.get('guidance'))}</td></tr>"
            for w in watch
        )
        watch_html = (
            '<h2>👀 Ideas previas fuera del top de hoy</h2>'
            '<p class="sub">Señales recientes que hoy no repiten. Si mantienes posición, '
            'revisa la guía; si no, ignóralas.</p>'
            '<table class="watch"><tr><th>Ticker</th><th>Señalado</th>'
            '<th>Composite entonces</th><th>Estado hoy</th><th>Guía</th></tr>'
            f'{rows}</table>'
        )

    # Ajustes de la capa de riesgo (que cambió el sistema respecto a la propuesta del LLM)
    adjustments = synthesis.get("risk_adjustments") or []
    adj_html = ""
    if adjustments:
        items = "".join(f"<li>{_esc(a)}</li>" for a in adjustments)
        adj_html = (
            '<h2>Ajustes automáticos de riesgo</h2>'
            '<p class="sub">Lo que la capa determinista (sin LLM) corrigió sobre la '
            'propuesta: stops por volatilidad, tamaños por riesgo fijo, vetos y trims.</p>'
            f'<ul class="adjlist">{items}</ul>'
        )

    # Sectores
    sector_html = ""
    sectors = synthesis.get("sector_exposure") or {}
    if sectors:
        rows = ""
        for s, pct in sectors.items():
            try:
                w = float(pct)
            except (TypeError, ValueError):
                w = 0
            rows += (
                f'<div class="sector"><span class="lbl">{_esc(s)}</span>'
                f'<span class="track"><span class="fill" style="width:{min(w,100):.0f}%;background:#3b82f6"></span></span>'
                f'<span class="num">{_esc(pct)}%</span></div>'
            )
        sector_html = f'<h2>Exposición por sector</h2>{rows}'

    # A evitar
    avoid = synthesis.get("assets_to_avoid") or []
    avoid_html = ""
    if avoid:
        avoid_html = (
            '<h2>Activos a evitar</h2>'
            f'<p><b>{_esc(", ".join(avoid))}</b></p>'
            f'<p class="sub">{_esc(synthesis.get("avoid_reasoning", ""))}</p>'
        )

    portfolio_note = synthesis.get("portfolio_note", "")
    note_html = f'<h2>Nota de cartera</h2><p>{_esc(portfolio_note)}</p>' if portfolio_note else ""

    cost_info = synthesis.get("_cost_summary") or {}
    cost_html = ""
    if cost_info.get("llm_calls"):
        cost_usd = cost_info.get("estimated_cost_usd", 0.0)
        cost_html = (
            f' · LLM: {int(cost_info["llm_calls"])} llamadas · '
            f'{int(cost_info.get("input_tokens", 0)):,} in / '
            f'{int(cost_info.get("output_tokens", 0)):,} out · '
            f'<b>${float(cost_usd):.4f}</b>'
        )

    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe scout — {now}</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
  <h1>Informe del scout small-cap</h1>
  <div class="sub">{now} · Régimen de mercado:
    <span class="regime {_esc(regime)}">{_esc(regime.replace('_',' '))}</span>
    · {len(picks)} picks · run <code>{_esc(run_id)[:8]}</code>{cost_html}</div>

  <div class="intro">
    <b>Cómo leer esto.</b> Cada tarjeta es una idea de inversión. El
    <b>Composite</b> (0-10) resume la calidad combinando Técnico, Fundamental y
    Sentimiento. La <b>Asimetría</b> es cuánto puedes ganar por cada unidad que
    arriesgas (buscamos ≥2,5:1). El <b>Objetivo</b> es dónde vender con ganancia
    y el <b>Stop</b> dónde salir para cortar pérdidas. El <b>Tamaño de posición</b>
    ya está calculado para que cada idea arriesgue lo mismo de tu capital.
    ¿Términos que no entiendes? → <a href="../../GLOSARIO.md">GLOSARIO.md</a>.
  </div>

  <div class="ctx"><b>Contexto de mercado.</b> {_esc(synthesis.get('market_context', 'N/A'))}</div>

  {cards}

  {watch_html}
  {adj_html}
  {sector_html}
  {avoid_html}
  {note_html}

  <div class="foot">
    Generado automáticamente por el scout multi-agente. <b>No es asesoramiento
    financiero.</b> Small-cap = alto riesgo: espera drawdowns &gt;25% y picks
    que pueden caer 50%+ en días. Glosario de términos: <a href="../../GLOSARIO.md">GLOSARIO.md</a>.
  </div>
</div></body></html>"""

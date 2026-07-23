"""
Punto de entrada principal del sistema multi-agente.

Comandos:
  python main.py run                           Ejecuta el pipeline una vez.
  python main.py schedule                      Arranca el scheduler autonomo.
  python main.py status                        Muestra los ultimos runs y picks.
  python main.py history TICKER                Historico de scores de un ticker.
  python main.py backtest                      Evalua picks pendientes.
  python main.py optimize TICKER [TICKER ...]  Optimizacion de portfolio via E2B.
  python main.py alerts                        Lista alertas recientes.
  python main.py last-report                   Imprime el ultimo informe.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

load_dotenv()  # cargar .env antes de importar nada que use os.getenv

# En Windows + PowerShell, sys.stdout suele ser cp1252 lo que rompe Rich al
# imprimir nombres europeos (Société, Hellofresh, etc.). Forzamos utf-8.
import os as _os, sys as _sys

if _sys.platform == "win32":
    _os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        _sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        _sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

logging.basicConfig(
    # LOG_LEVEL del .env (antes estaba documentado pero se ignoraba: el nivel
    # quedaba hardcodeado a INFO hiciera lo que hiciera el usuario).
    level=getattr(logging, _os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

app = typer.Typer(
    add_completion=False,
    help="Sistema multi-agente de analisis bursatil.",
)
# legacy_windows=False evita el rendering por win32 console (cp1252) y usa UTF-8.
console = Console(legacy_windows=False)


def _load_watchlist() -> dict:
    with open("config/watchlist.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
@app.command("run")
def cmd_run() -> None:
    """Ejecuta el pipeline una vez."""
    from agents.supervisor_agent import run_pipeline
    from storage.db import init_db

    init_db()
    watchlist = _load_watchlist()

    # En el modo SCOUT (post-pivote Fase 3) el watchlist no contiene listas
    # de tickers fijas, sino criterios de screening. Mostramos esos.
    stock_cfg  = watchlist.get("stock_screener",  {})
    crypto_cfg = watchlist.get("crypto_screener", {})
    console.print(Panel.fit(
        "[bold cyan]Lanzando pipeline multi-agente (small-cap scout)...[/bold cyan]\n"
        f"Stock screener: max {stock_cfg.get('max_candidates', 25)} candidatos "
        f"(${stock_cfg.get('min_market_cap', 0)/1e6:.0f}M-${stock_cfg.get('max_market_cap', 0)/1e9:.0f}B)\n"
        f"Crypto screener: max {crypto_cfg.get('max_candidates', 10)} candidatos "
        f"(rank {crypto_cfg.get('min_market_cap_rank', 30)}-{crypto_cfg.get('max_market_cap_rank', 150)})",
        border_style="cyan",
    ))

    report_path = run_pipeline(watchlist)
    console.print(f"\n[bold green]Pipeline completado.[/bold green] Informe: {report_path}")

    # Informe HTML visual (Ajuste 2): mismo contenido en tarjetas, abrible en navegador.
    if report_path and report_path.endswith(".md"):
        html_path = report_path[:-3] + ".html"
        if Path(html_path).exists():
            console.print(f"[bold cyan]Informe visual (HTML):[/bold cyan] {html_path}")
            console.print("[dim]Ábrelo en el navegador. Glosario de términos: GLOSARIO.md[/dim]\n")

    if report_path and Path(report_path).exists():
        console.print(Markdown(Path(report_path).read_text(encoding="utf-8")))


# ============================================================
@app.command("schedule")
def cmd_schedule() -> None:
    """Arranca el scheduler autonomo (Ctrl+C para parar)."""
    from scheduler.scheduler import main as sched_main
    sched_main()


# ============================================================
@app.command("status")
def cmd_status(n: int = typer.Option(5, help="Numero de runs a mostrar")) -> None:
    """Estado de los ultimos runs y top picks recientes."""
    from storage.db import AgentRun, Alert, TopPick, get_session, init_db

    init_db()
    with get_session() as session:
        runs = (
            session.query(AgentRun)
            .order_by(AgentRun.started_at.desc())
            .limit(n)
            .all()
        )

        run_tbl = Table(title=f"Ultimos {n} runs", show_lines=False)
        run_tbl.add_column("Inicio", style="cyan")
        run_tbl.add_column("Estado")
        run_tbl.add_column("Duracion")
        run_tbl.add_column("Stocks")
        run_tbl.add_column("Crypto")
        run_tbl.add_column("Report")

        for r in runs:
            color = {
                "completed": "green",
                "running":   "yellow",
                "failed":    "red",
            }.get(r.status, "white")
            run_tbl.add_row(
                r.started_at.strftime("%Y-%m-%d %H:%M") if r.started_at else "-",
                f"[{color}]{r.status}[/{color}]",
                f"{r.duration_s:.0f}s" if r.duration_s else "-",
                str(r.n_stocks or 0),
                str(r.n_crypto or 0),
                Path(r.report_path).name if r.report_path else "-",
            )
        console.print(run_tbl)

        picks = (
            session.query(TopPick)
            .order_by(TopPick.picked_at.desc())
            .limit(10)
            .all()
        )
        if picks:
            pick_tbl = Table(title="Top picks recientes")
            pick_tbl.add_column("Fecha", style="cyan")
            pick_tbl.add_column("#", justify="right")
            pick_tbl.add_column("Ticker", style="bold")
            pick_tbl.add_column("Tipo")
            pick_tbl.add_column("Score", justify="right")
            pick_tbl.add_column("Conf", justify="right")
            pick_tbl.add_column("Entry", justify="right")
            for p in picks:
                pick_tbl.add_row(
                    p.picked_at.strftime("%Y-%m-%d"),
                    str(p.rank or "-"),
                    p.ticker,
                    p.asset_type or "-",
                    f"{p.composite_score:.1f}" if p.composite_score else "-",
                    f"{int((p.confidence or 0) * 100)}%",
                    f"{p.entry_price:.2f}" if p.entry_price else "-",
                )
            console.print(pick_tbl)

        unack = (
            session.query(Alert)
            .filter_by(acknowledged=False)
            .order_by(Alert.created_at.desc())
            .limit(5)
            .all()
        )
        if unack:
            console.print("\n[bold yellow]Alertas sin reconocer:[/bold yellow]")
            for a in unack:
                sev_color = {"info": "blue", "warning": "yellow", "critical": "red"}.get(
                    a.severity, "white"
                )
                console.print(
                    f"  [[{sev_color}]{a.severity.upper()}[/{sev_color}]] "
                    f"{a.created_at.strftime('%Y-%m-%d %H:%M')} {a.ticker}: {a.title}"
                )


# ============================================================
@app.command("history")
def cmd_history(ticker: str, limit: int = typer.Option(20, help="Numero de entradas")) -> None:
    """Historico de scores de un ticker."""
    from storage.db import get_historical_scores, init_db
    init_db()
    rows = get_historical_scores(ticker.upper(), limit)
    if not rows:
        console.print(f"[yellow]Sin historico para {ticker}[/yellow]")
        return

    tbl = Table(title=f"Historico de {ticker.upper()}")
    tbl.add_column("Fecha")
    tbl.add_column("Composite", justify="right")
    tbl.add_column("Recomendacion")
    tbl.add_column("Precio", justify="right")
    for row in rows:
        tbl.add_row(
            row["date"],
            f"{row['composite']:.2f}" if row["composite"] else "-",
            row["recommendation"] or "-",
            f"{row['price']:.2f}" if row["price"] else "-",
        )
    console.print(tbl)


# ============================================================
@app.command("backtest")
def cmd_backtest() -> None:
    """Evalua picks pendientes (>= lookback_days desde picked_at)."""
    from backtesting.backtester import run_pending_backtests
    from storage.db import init_db
    init_db()
    n = run_pending_backtests()
    console.print(
        f"[green]Evaluados {n} (pick, horizonte)[/green] "
        "[dim]+ shadow-tracking de todos los finalistas (ver log)[/dim]"
    )


# ============================================================
@app.command("update-prices")
def cmd_update_prices(
    days_back: int = typer.Option(400, help="Ventana de historial a rellenar (dias naturales)"),
    max_calls: int = typer.Option(60, help="Tope de llamadas esta pasada (free tier: 5/min)"),
) -> None:
    """
    Rellena el cache local de velas diarias con Polygon (grouped daily).
    Idempotente: salta las fechas ya presentes. El bootstrap de ~1.5 anyos son
    ~280 llamadas; en el free tier (5/min) hazlo por tandas repitiendo el comando
    (p.ej. --max-calls 60 varias veces) hasta que 'dias pendientes' sea 0.
    """
    from collectors.polygon_collector import polygon_available, update_price_store
    from storage.db import init_db

    init_db()
    if not polygon_available():
        console.print("[red]POLYGON_API_KEY no configurada. Edita .env.[/red]")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Actualizando cache de precios (max {max_calls} llamadas)...[/cyan]")
    stats = update_price_store(days_back=days_back, max_calls=max_calls)
    console.print(
        f"[green]Dias nuevos: {stats['days_fetched']} | "
        f"velas insertadas: {stats['bars_inserted']} | "
        f"dias pendientes: {stats['days_pending']}[/green]"
    )
    if stats["days_pending"] > 0:
        console.print(
            "[yellow]Quedan dias por descargar. Repite el comando "
            "(el free tier limita a 5/min).[/yellow]"
        )


# ============================================================
@app.command("optimize")
def cmd_optimize(tickers: list[str] = typer.Argument(..., help="Tickers a optimizar")) -> None:
    """Optimizacion mean-variance de un portfolio via sandbox E2B."""
    from sandbox.e2b_runner import is_available, quick_portfolio_optimization

    if not is_available():
        console.print("[red]E2B no configurado. Edita .env con E2B_API_KEY.[/red]")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Optimizando {len(tickers)} activos en sandbox E2B...[/cyan]")
    result = quick_portfolio_optimization(tickers)
    if result.success:
        console.print(Panel(result.stdout, title="Portfolio optimo", border_style="green"))
    else:
        console.print(Panel(
            f"[red]{result.error}[/red]\n\n{result.stderr}",
            title="Error en sandbox",
            border_style="red",
        ))


# ============================================================
@app.command("alerts")
def cmd_alerts(all: bool = typer.Option(False, help="Mostrar tambien las reconocidas")) -> None:
    """Lista alertas (por defecto, solo las pendientes)."""
    from storage.db import Alert, get_session, init_db
    init_db()
    with get_session() as session:
        q = session.query(Alert).order_by(Alert.created_at.desc()).limit(20)
        if not all:
            q = q.filter_by(acknowledged=False)
        alerts = q.all()

    if not alerts:
        console.print("[green]Sin alertas[/green]")
        return

    tbl = Table(title="Alertas")
    tbl.add_column("Fecha")
    tbl.add_column("Severidad")
    tbl.add_column("Ticker")
    tbl.add_column("Titulo")
    tbl.add_column("Reconocida")
    for a in alerts:
        sev_color = {"info": "blue", "warning": "yellow", "critical": "red"}.get(
            a.severity, "white"
        )
        tbl.add_row(
            a.created_at.strftime("%Y-%m-%d %H:%M"),
            f"[{sev_color}]{a.severity}[/{sev_color}]",
            a.ticker,
            a.title or "",
            "si" if a.acknowledged else "no",
        )
    console.print(tbl)


# ============================================================
@app.command("last-report")
def cmd_last_report() -> None:
    """Renderiza el ultimo informe markdown."""
    reports_dir = Path("outputs/reports")
    if not reports_dir.exists():
        console.print("[yellow]No hay informes todavia[/yellow]")
        return
    reports = sorted(reports_dir.glob("*.md"))
    if not reports:
        console.print("[yellow]No hay informes todavia[/yellow]")
        return
    latest = reports[-1]
    console.print(Panel.fit(f"[bold cyan]Informe:[/bold cyan] {latest.name}", border_style="cyan"))
    console.print(Markdown(latest.read_text(encoding="utf-8")))


# ============================================================
@app.command("performance")
def cmd_performance(
    asset_type: str = typer.Option(None, help="Filtrar por tipo: stock | crypto"),
) -> None:
    """Dashboard completo de rendimiento del seleccionador."""
    from analysis.performance import build_report
    from storage.db import init_db

    init_db()
    rep = build_report(asset_type=asset_type)

    console.print(Panel.fit(
        f"[bold cyan]Performance del seleccionador[/bold cyan]\n"
        f"Picks totales: [bold]{rep.total_picks}[/bold] | "
        f"Backtesteados: [bold]{rep.backtested_picks}[/bold]"
        + (f" | Filtro: {asset_type}" if asset_type else ""),
        border_style="cyan",
    ))

    if rep.backtested_picks == 0:
        console.print(
            "\n[yellow]Sin datos de backtest todavia. Espera 7+ dias desde el "
            "primer pick y ejecuta `python main.py backtest`.[/yellow]"
        )
        return

    # ---------- Tabla por horizonte (metricas scout) ----------
    if rep.by_horizon:
        tbl = Table(title="Rendimiento por horizonte (scout metrics)",
                    show_header=True, header_style="bold")
        tbl.add_column("H", justify="right")
        tbl.add_column("N", justify="right")
        tbl.add_column("Win%", justify="right")
        tbl.add_column("Homerun%", justify="right", header_style="bold green")
        tbl.add_column("Disaster%", justify="right", header_style="bold red")
        tbl.add_column("Ret medio", justify="right")
        tbl.add_column("Mediana", justify="right")
        tbl.add_column("Alpha", justify="right")
        tbl.add_column("W/L ratio", justify="right")
        tbl.add_column("Sharpe", justify="right")
        tbl.add_column("Sortino", justify="right")
        tbl.add_column("MaxDD", justify="right")
        for h in rep.by_horizon:
            color = "green" if h.mean_return > 0 else "red"
            alpha_color = "green" if (h.mean_alpha or 0) > 0 else "red"
            wl_color = "green" if (h.winner_loser_ratio or 0) > 1.5 else \
                       "yellow" if (h.winner_loser_ratio or 0) > 1 else "red"
            hr_color = "green" if h.homerun_rate >= 10 else "yellow"
            tbl.add_row(
                f"{h.horizon}d",
                str(h.n),
                f"{h.win_rate}%",
                f"[{hr_color}]{h.homerun_rate}%[/{hr_color}]",
                f"[red]{h.disaster_rate}%[/red]",
                f"[{color}]{h.mean_return:+.2f}%[/{color}]",
                f"{h.median_return:+.2f}%",
                f"[{alpha_color}]{h.mean_alpha:+.2f}%[/{alpha_color}]"
                    if h.mean_alpha is not None else "N/A",
                f"[{wl_color}]{h.winner_loser_ratio:.2f}[/{wl_color}]"
                    if h.winner_loser_ratio is not None else "N/A",
                f"{h.sharpe:.2f}" if h.sharpe is not None else "N/A",
                f"{h.sortino:.2f}" if h.sortino is not None else "N/A",
                f"{h.max_drawdown:.1f}%" if h.max_drawdown is not None else "N/A",
            )
        console.print(tbl)
        console.print(
            "[dim]Para scout: Homerun% >10% y W/L ratio >2 son los KPIs clave. "
            "Win rate por debajo del 50% es ACEPTABLE si W/L > 2.[/dim]"
        )

    # ---------- Contribucion por agente ----------
    if rep.agent_contributions:
        tbl = Table(title="Aporte predictivo por agente (horizonte 30d)")
        tbl.add_column("Agente", style="bold")
        tbl.add_column("N", justify="right")
        tbl.add_column("Correlacion score~return", justify="right")
        tbl.add_column("Score medio en winners", justify="right")
        tbl.add_column("Score medio en losers", justify="right")
        for c in rep.agent_contributions:
            corr_color = "green" if (c.correlation or 0) > 0.1 else \
                         "red" if (c.correlation or 0) < -0.1 else "yellow"
            tbl.add_row(
                c.agent,
                str(c.n),
                f"[{corr_color}]{c.correlation:+.3f}[/{corr_color}]"
                    if c.correlation is not None else "N/A",
                f"{c.mean_score_in_winners:.2f}"
                    if c.mean_score_in_winners is not None else "-",
                f"{c.mean_score_in_losers:.2f}"
                    if c.mean_score_in_losers is not None else "-",
            )
        console.print(tbl)
        console.print(
            "[dim]Correlacion > 0.1 = agente predice bien. < 0 = agente confunde.[/dim]"
        )

    # ---------- Calibracion de confidence ----------
    if rep.calibration:
        tbl = Table(title="Calibracion de confidence (horizonte 30d)")
        tbl.add_column("Bucket confidence")
        tbl.add_column("N", justify="right")
        tbl.add_column("Win rate", justify="right")
        tbl.add_column("Esperado*", justify="right")
        tbl.add_column("Ret medio", justify="right")
        for b in rep.calibration:
            midpoint = (b.confidence_low + b.confidence_high) / 2 * 100
            diff = b.win_rate - midpoint
            color = "green" if abs(diff) < 10 else "yellow" if abs(diff) < 20 else "red"
            tbl.add_row(
                b.bucket_label,
                str(b.n),
                f"[{color}]{b.win_rate}%[/{color}]",
                f"{midpoint:.0f}%",
                f"{b.mean_return:+.2f}%",
            )
        console.print(tbl)
        console.print(
            "[dim]*Si esta calibrado, win-rate ~ midpoint del bucket. "
            "Desviacion grande = LLM over/underconfident.[/dim]"
        )

    # ---------- Mejores y peores picks ----------
    if rep.best_picks:
        tbl = Table(title="Top 5 mejores picks (30d)")
        tbl.add_column("Ticker", style="bold")
        tbl.add_column("Fecha")
        tbl.add_column("Conf", justify="right")
        tbl.add_column("Composite", justify="right")
        tbl.add_column("Return %", justify="right")
        tbl.add_column("Alpha %", justify="right")
        for p in rep.best_picks:
            tbl.add_row(
                p["ticker"],
                p["picked_at"],
                f"{int((p['confidence'] or 0) * 100)}%",
                f"{p['composite_score']:.1f}" if p['composite_score'] else "-",
                f"[green]{p['return_pct']:+.2f}[/green]",
                f"{p['alpha_pct']:+.2f}" if p['alpha_pct'] is not None else "N/A",
            )
        console.print(tbl)

    if rep.worst_picks:
        tbl = Table(title="Top 5 peores picks (30d)")
        tbl.add_column("Ticker", style="bold")
        tbl.add_column("Fecha")
        tbl.add_column("Conf", justify="right")
        tbl.add_column("Composite", justify="right")
        tbl.add_column("Return %", justify="right")
        tbl.add_column("Alpha %", justify="right")
        for p in rep.worst_picks:
            tbl.add_row(
                p["ticker"],
                p["picked_at"],
                f"{int((p['confidence'] or 0) * 100)}%",
                f"{p['composite_score']:.1f}" if p['composite_score'] else "-",
                f"[red]{p['return_pct']:+.2f}[/red]",
                f"{p['alpha_pct']:+.2f}" if p['alpha_pct'] is not None else "N/A",
            )
        console.print(tbl)

    # ---------- Scorecard del critico (Fase 1, via shadow) ----------
    from analysis.performance import compute_critic_scorecard, compute_selection_value

    scorecard = compute_critic_scorecard()
    if scorecard:
        tbl = Table(title="Scorecard del critico (retorno forward shadow, 30d)")
        tbl.add_column("Veredicto", style="bold")
        tbl.add_column("N", justify="right")
        tbl.add_column("Ret medio", justify="right")
        tbl.add_column("Win rate", justify="right")
        for s in scorecard:
            color = {"keep": "green", "trim": "yellow", "veto": "red"}.get(s["verdict"], "white")
            tbl.add_row(
                f"[{color}]{s['verdict']}[/{color}]",
                str(s["n"]),
                f"{s['mean_return']:+.2f}%",
                f"{s['win_rate']}%",
            )
        console.print(tbl)
        console.print(
            "[dim]Si 'veto' NO rinde peor que 'keep', el critico no anade valor.[/dim]"
        )

    # ---------- Valor de la seleccion (Fase 1, via shadow) ----------
    sel = compute_selection_value()
    if sel:
        def _fmt(v, n):
            return f"{v:+.2f}%  (n={n})" if v is not None else "N/A"
        console.print(Panel.fit(
            f"[bold]Valor de la seleccion (retornos shadow, {sel['horizon_days']}d)[/bold]\n"
            f"  Todos los analizados:     {_fmt(sel['mean_all'], sel['n_all'])}\n"
            f"  Top-3 por composite:      {_fmt(sel['mean_top_composite'], sel['n_top_composite'])}\n"
            f"  Picks finales (Opus+critico): {_fmt(sel['mean_picks'], sel['n_picks'])}\n\n"
            "[dim]Si picks <= top-composite de forma persistente, la sintesis "
            "no anade valor de seleccion.[/dim]",
            border_style="cyan",
        ))

    # ---------- Pesos sugeridos ----------
    if rep.suggested_weights:
        sw = rep.suggested_weights
        weights = sw.get("weights", {})
        console.print(Panel.fit(
            f"[bold]Pesos sugeridos por correlacion[/bold] "
            f"(n={sw.get('sample_size')}, horizonte={sw.get('horizon_days')}d)\n\n"
            f"  technical:   {weights.get('technical', 0):.2%}\n"
            f"  fundamental: {weights.get('fundamental', 0):.2%}\n"
            f"  sentiment:   {weights.get('sentiment', 0):.2%}\n\n"
            f"[dim]Aplicalos con `python main.py reweight`[/dim]",
            border_style="cyan",
        ))


# ============================================================
@app.command("reweight")
def cmd_reweight(
    horizon: int = typer.Option(30, help="Horizonte en dias para aprender los pesos"),
    dry_run: bool = typer.Option(False, help="Solo muestra los pesos, no los guarda"),
) -> None:
    """Recalcula y aplica los pesos del composite score basados en backtest."""
    from analysis.performance import auto_reweight, compute_suggested_weights
    from storage.db import init_db

    init_db()

    if dry_run:
        for at in ("stock", "crypto"):
            sug = compute_suggested_weights(horizon, at)
            if sug:
                console.print(f"[cyan]{at}[/cyan]: {sug['weights']} "
                              f"(n={sug['sample_size']})")
            else:
                console.print(f"[yellow]{at}: datos insuficientes[/yellow]")
        return

    applied = auto_reweight(horizon=horizon)
    if not applied:
        console.print("[yellow]Sin datos suficientes para reajustar pesos.[/yellow]")
        console.print(
            "[dim]Necesitas al menos 20 picks backtesteados al horizonte indicado.[/dim]"
        )
        return

    for asset_type, sug in applied.items():
        console.print(Panel.fit(
            f"[bold green]Aplicado: {asset_type}[/bold green]\n"
            f"  technical:   {sug['weights'].get('technical', 0):.2%}\n"
            f"  fundamental: {sug['weights'].get('fundamental', 0):.2%}\n"
            f"  sentiment:   {sug['weights'].get('sentiment', 0):.2%}\n"
            f"  sample size: {sug['sample_size']}",
            border_style="green",
        ))


# ============================================================
@app.command("weights")
def cmd_weights() -> None:
    """Muestra los pesos activos actualmente para cada tipo de activo."""
    from storage.db import get_active_weights, init_db
    init_db()
    tbl = Table(title="Pesos del composite score")
    tbl.add_column("Asset type")
    tbl.add_column("Technical", justify="right")
    tbl.add_column("Fundamental", justify="right")
    tbl.add_column("Sentiment", justify="right")
    tbl.add_column("Fuente")
    for at in ("stock", "crypto"):
        w = get_active_weights(at)
        tbl.add_row(
            at,
            f"{w.get('technical', 0):.1%}",
            f"{w.get('fundamental', 0):.1%}",
            f"{w.get('sentiment', 0):.1%}",
            w.get("_source", "?"),
        )
    console.print(tbl)


# ============================================================
@app.command("screen")
def cmd_screen() -> None:
    """Muestra qu\u00e9 candidatos pasar\u00edan los filtros del screener HOY (sin LLM)."""
    import yaml
    from screeners.crypto_screener import screen_crypto
    from screeners.stock_screener import screen_stocks

    console.print(Panel.fit(
        "[bold cyan]Screening preview (sin LLM, sin coste)[/bold cyan]",
        border_style="cyan",
    ))

    with open("config/watchlist.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open("config/universe.yaml", "r", encoding="utf-8") as f:
        universe = yaml.safe_load(f)

    stock_universe = (universe.get("stocks_usa") or []) + (universe.get("stocks_europe") or [])
    console.print(f"\nAnalizando {len(stock_universe)} tickers del universo base...\n")

    candidates = screen_stocks(stock_universe, cfg.get("stock_screener", {}))

    if candidates:
        tbl = Table(title=f"Stock candidates ({len(candidates)})", show_lines=False)
        tbl.add_column("#", justify="right")
        tbl.add_column("Ticker", style="bold")
        tbl.add_column("Name")
        tbl.add_column("Sector")
        tbl.add_column("MCap", justify="right")
        tbl.add_column("Price", justify="right")
        tbl.add_column("Ret 1mo", justify="right")
        tbl.add_column("Ret 3mo", justify="right")
        tbl.add_column("Vol spike", justify="right")
        tbl.add_column("RSI", justify="right")
        tbl.add_column("52w high %", justify="right")
        tbl.add_column("Score", justify="right", header_style="bold green")
        tbl.add_column("Why passed")
        for i, c in enumerate(candidates, 1):
            mc_str = f"${c.market_cap / 1e6:.0f}M" if c.market_cap < 1e9 else f"${c.market_cap / 1e9:.1f}B"
            ret1 = f"[green]{c.return_1mo:+.1f}%[/green]" if (c.return_1mo or 0) > 0 \
                   else f"[red]{c.return_1mo:+.1f}%[/red]" if c.return_1mo is not None else "-"
            ret3 = f"[green]{c.return_3mo:+.1f}%[/green]" if (c.return_3mo or 0) > 0 \
                   else f"[red]{c.return_3mo:+.1f}%[/red]" if c.return_3mo is not None else "-"
            vs = f"[yellow]{c.volume_spike:.2f}x[/yellow]" if (c.volume_spike or 1) > 1.5 \
                 else f"{c.volume_spike:.2f}x" if c.volume_spike else "-"
            tbl.add_row(
                str(i),
                c.ticker,
                (c.name or "")[:25],
                (c.sector or "")[:15],
                mc_str,
                f"${c.price:.2f}",
                ret1,
                ret3,
                vs,
                f"{c.rsi_14:.0f}" if c.rsi_14 is not None else "-",
                f"{c.pct_from_52w_high:+.1f}%" if c.pct_from_52w_high is not None else "-",
                f"{c.momentum_score:.0f}",
                ", ".join(c.why_passed[:2]),
            )
        console.print(tbl)
    else:
        console.print("[yellow]Ningun stock paso los filtros hoy.[/yellow]")

    # Crypto
    console.print("\n[cyan]Crypto screening...[/cyan]\n")
    crypto_cands = screen_crypto(cfg.get("crypto_screener", {}))
    if crypto_cands:
        tbl = Table(title=f"Crypto candidates ({len(crypto_cands)})")
        tbl.add_column("#", justify="right")
        tbl.add_column("Symbol", style="bold")
        tbl.add_column("Name")
        tbl.add_column("Rank", justify="right")
        tbl.add_column("Price", justify="right")
        tbl.add_column("24h", justify="right")
        tbl.add_column("7d", justify="right")
        tbl.add_column("30d", justify="right")
        tbl.add_column("ATH dist", justify="right")
        tbl.add_column("Score", justify="right", header_style="bold green")
        for i, c in enumerate(crypto_cands, 1):
            def color_pct(v):
                if v is None: return "-"
                col = "green" if v > 0 else "red"
                return f"[{col}]{v:+.1f}%[/{col}]"
            tbl.add_row(
                str(i),
                c.symbol,
                c.name[:25],
                str(c.market_cap_rank),
                f"${c.price:,.4f}" if c.price < 1 else f"${c.price:,.2f}",
                color_pct(c.change_24h),
                color_pct(c.change_7d),
                color_pct(c.change_30d),
                f"{c.ath_distance_pct:+.1f}%" if c.ath_distance_pct is not None else "-",
                f"{c.momentum_score:.0f}",
            )
        console.print(tbl)
    else:
        console.print("[yellow]Ninguna crypto paso los filtros hoy.[/yellow]")

    console.print(
        "\n[dim]Estos son los candidatos que el pipeline analizara con LLMs.[/dim]"
        "\n[dim]Para ejecutar el analisis completo: python main.py run[/dim]"
    )


# ============================================================
@app.command("check")
def cmd_check() -> None:
    """Verifica config del entorno y conectividad con LiteLLM."""
    import os
    import requests

    console.print(Panel.fit("[bold]Verificando configuracion[/bold]", border_style="cyan"))

    checks: list[tuple[str, str]] = []

    # GOOGLE_API_KEY ya no se usa: tecnico+sentiment corren en gpt-4o-mini (OpenAI).
    # SEC_EDGAR_USER_AGENT y POLYGON son opcionales (amplian universo / evitan
    # el rate-limit de yfinance) pero se muestran para diagnostico.
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY",
                "NEWS_API_KEY", "SEC_EDGAR_USER_AGENT", "POLYGON_API_KEY",
                "E2B_API_KEY"):
        val = os.getenv(var, "")
        # Placeholders conocidos: "REEMPLAZAR" (varias claves) o la plantilla de
        # SEC_EDGAR_USER_AGENT ("Nombre Apellido tuemail@dominio.com").
        low = val.upper()
        is_placeholder = (
            not val
            or "REEMPLAZAR" in low
            or "NOMBRE APELLIDO" in low
            or "TUEMAIL@DOMINIO" in low
        )
        if not is_placeholder:
            checks.append((var, "[green]OK[/green]"))
        else:
            checks.append((var, "[yellow]NO CONFIGURADO[/yellow]"))

    base_url = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
    if os.getenv("LITELLM_USE_PROXY", "true").lower() == "true":
        try:
            r = requests.get(f"{base_url}/health/liveliness", timeout=5)
            checks.append(("LiteLLM proxy",
                           "[green]OK[/green]" if r.ok else f"[red]HTTP {r.status_code}[/red]"))
        except Exception as exc:
            checks.append(("LiteLLM proxy", f"[red]{exc}[/red]"))
    else:
        checks.append(("LiteLLM proxy", "[blue]disabled (modo directo)[/blue]"))

    tbl = Table()
    tbl.add_column("Componente")
    tbl.add_column("Estado")
    for name, status in checks:
        tbl.add_row(name, status)
    console.print(tbl)


if __name__ == "__main__":
    app()

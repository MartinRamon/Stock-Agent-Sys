"""
Scheduler autonomo con APScheduler.
Ejecuta el pipeline segun cron + backtest semanal de picks viejos.
"""
from __future__ import annotations

import logging
import os

import yaml
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv

load_dotenv()  # asegura que .env este disponible para los agentes

from agents.supervisor_agent import run_pipeline  # noqa: E402

logger = logging.getLogger(__name__)


def load_watchlist(path: str = "config/watchlist.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def scheduled_analysis_run() -> None:
    logger.info("=== Scheduled ANALYSIS run triggered ===")
    try:
        watchlist = load_watchlist()
        report = run_pipeline(watchlist)
        logger.info("=== Analysis complete. Report: %s ===", report)
    except Exception:
        logger.exception("Scheduled analysis failed")


def scheduled_backtest_run() -> None:
    logger.info("=== Scheduled BACKTEST run triggered ===")
    try:
        from backtesting.backtester import run_pending_backtests
        n = run_pending_backtests()
        logger.info("=== Backtest complete. %d picks evaluated ===", n)
    except Exception:
        logger.exception("Scheduled backtest failed")


def main() -> None:
    logging.basicConfig(
        # LOG_LEVEL del .env (antes documentado pero ignorado).
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    watchlist = load_watchlist()
    schedule_time = watchlist["analysis"].get("schedule_time", "07:00")
    hour, minute = schedule_time.split(":")
    # day_of_week vacio/null => diario; "mon" => solo lunes (run semanal).
    dow = (watchlist["analysis"].get("schedule_day_of_week") or "").strip() or None

    scheduler = BlockingScheduler(timezone="Europe/Madrid")

    trigger_kwargs = {"hour": int(hour), "minute": int(minute)}
    if dow:
        trigger_kwargs["day_of_week"] = dow
    scheduler.add_job(
        scheduled_analysis_run,
        trigger=CronTrigger(**trigger_kwargs),
        id="scheduled_analysis",
        name="Scheduled Multi-Agent Analysis",
        misfire_grace_time=3600,
        coalesce=True,
        max_instances=1,
    )

    # Backtest cada domingo a las 09:00
    if watchlist.get("backtesting", {}).get("enabled", True):
        scheduler.add_job(
            scheduled_backtest_run,
            trigger=CronTrigger(day_of_week="sun", hour=9, minute=0),
            id="weekly_backtest",
            name="Weekly Top Picks Backtest",
            misfire_grace_time=7200,
            coalesce=True,
        )

    logger.info("Scheduler started.")
    logger.info(
        "  - Analysis: %s at %s (Europe/Madrid)",
        f"every {dow}" if dow else "every day", schedule_time,
    )
    logger.info("  - Backtest: every Sunday at 09:00")
    logger.info("Press Ctrl+C to stop")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped")


if __name__ == "__main__":
    main()

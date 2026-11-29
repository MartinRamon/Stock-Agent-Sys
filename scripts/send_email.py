"""
Envio de informe por correo electronico via Gmail SMTP (SSL 465).
Sin dependencias externas: solo libreria estandar de Python.

Variables de entorno:
  GMAIL_APP_PASSWORD   (obligatoria para enviar; si falta, avisa y sale 0)
  EMAIL_TO             (opcional; default: martinramonpardo1@gmail.com)
  EMAIL_FROM           (opcional; default: igual que EMAIL_TO)
  RUN_URL              (opcional; enlace a la ejecucion de GitHub Actions)

Uso:
  python scripts/send_email.py --mode run
  python scripts/send_email.py --mode backtest
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import os
import smtplib
import sys
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [email] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_EMAIL_TO = "martinramonpardo1@gmail.com"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def _latest_file(directory: str, pattern: str) -> Optional[Path]:
    d = Path(directory)
    if not d.exists():
        return None
    matches = sorted(d.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def build_email_message(
    *,
    mode: str,
    email_from: str,
    email_to: str,
    reports_dir: str = "outputs/reports",
    backtests_dir: str = "outputs/backtests",
    run_url: str = "",
) -> Optional[EmailMessage]:
    """Construye el EmailMessage (texto plano + HTML + adjunto) o None si no hay informe."""
    today = datetime.now().strftime("%d/%m/%Y")

    if mode == "backtest":
        md_path = _latest_file(backtests_dir, "*.md")
        if md_path is None:
            logger.info("No hay resumen de backtest para enviar por correo.")
            return None
        md_text = md_path.read_text(encoding="utf-8")
        subject = f"[Stock Scout Backtest] {today} — Evaluación semanal"
        link_html = (
            f'<p style="font-size:13px;"><a href="{html.escape(run_url)}">'
            f"Ver ejecución completa en GitHub Actions</a></p>"
            if run_url
            else ""
        )
        html_body = (
            "<!DOCTYPE html><html lang='es'><body style='font-family:-apple-system,Segoe UI,Arial,sans-serif;"
            "background:#0f1420;color:#e6e9ef;padding:20px;'>"
            f"{link_html}"
            f"<pre style='white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:13px;'>"
            f"{html.escape(md_text)}</pre></body></html>"
        )
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = email_from
        msg["To"] = email_to
        msg.set_content(f"{md_text}\n\n{run_url}".strip())
        msg.add_alternative(html_body, subtype="html")
        return msg

    # mode == "run"
    md_path = _latest_file(reports_dir, "*_analysis.md")
    if md_path is None:
        logger.info("No hay informe de analisis en %s para enviar.", reports_dir)
        return None

    md_text = md_path.read_text(encoding="utf-8")
    html_path = md_path.with_suffix(".html")
    synth_path = Path(str(md_path)[:-3] + "_synthesis.json")

    regime = "N/A"
    n_picks = 0
    cost_str = ""
    if synth_path.exists():
        try:
            synth = (json.loads(synth_path.read_text(encoding="utf-8")) or {}).get("synthesis") or {}
            regime = str(synth.get("macro_regime") or "N/A").upper()
            n_picks = len(synth.get("top_picks") or [])
            cost_usd = (synth.get("_cost_summary") or {}).get("estimated_cost_usd")
            if isinstance(cost_usd, (int, float)):
                cost_str = f" · ${cost_usd:.3f}"
        except Exception as exc:
            logger.debug("No se pudo leer metadata de synthesis JSON: %s", exc)

    picks_label = "1 idea" if n_picks == 1 else f"{n_picks} ideas"
    subject = f"[Stock Scout] {today} — {regime} · {picks_label}{cost_str}"

    if html_path.exists():
        html_body = html_path.read_text(encoding="utf-8")
        if run_url and "<body>" in html_body:
            banner = (
                '<body><div style="background:#141a27;border-bottom:1px solid #263043;'
                'padding:10px 20px;font-size:12px;text-align:center;">'
                f'<a href="{html.escape(run_url)}" style="color:#7dd3fc;text-decoration:none;">'
                "Abrir ejecución y artefactos en GitHub Actions →</a></div>"
            )
            html_body = html_body.replace("<body>", banner, 1)
    else:
        html_body = (
            "<!DOCTYPE html><html lang='es'><body style='font-family:sans-serif;padding:16px;'>"
            f"<pre style='white-space:pre-wrap;'>{html.escape(md_text)}</pre></body></html>"
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = email_from
    msg["To"] = email_to
    plain_body = md_text + (f"\n\nGitHub Actions: {run_url}" if run_url else "")
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")

    if html_path.exists():
        msg.add_attachment(
            html_path.read_bytes(),
            maintype="text",
            subtype="html",
            filename=html_path.name,
        )

    return msg


def send_report_email(
    *,
    mode: str = "run",
    reports_dir: Optional[str] = None,
    backtests_dir: Optional[str] = None,
) -> bool:
    """Envia el ultimo informe por Gmail SMTP. Devuelve True si se envio."""
    # Google muestra las App Passwords con espacios cada 4 caracteres; los quitamos.
    app_password = "".join((os.getenv("GMAIL_APP_PASSWORD") or "").split())
    if not app_password or "REEMPLAZAR" in app_password.upper():
        logger.warning(
            "GMAIL_APP_PASSWORD no configurado; se omite el envio por correo."
        )
        return False

    email_to = (os.getenv("EMAIL_TO") or "").strip() or DEFAULT_EMAIL_TO
    email_from = (os.getenv("EMAIL_FROM") or "").strip() or email_to
    run_url = (os.getenv("RUN_URL") or "").strip()

    msg = build_email_message(
        mode=mode,
        email_from=email_from,
        email_to=email_to,
        reports_dir=reports_dir or os.getenv("REPORTS_DIR", "outputs/reports"),
        backtests_dir=backtests_dir or os.getenv("BACKTESTS_DIR", "outputs/backtests"),
        run_url=run_url,
    )
    if msg is None:
        return False

    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
        smtp.login(email_from, app_password)
        smtp.send_message(msg)

    logger.info("Correo enviado a %s | Asunto: %s", email_to, msg["Subject"])
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Enviar ultimo informe de Stock Scout por Gmail.")
    parser.add_argument("--mode", choices=("run", "backtest"), default="run")
    args = parser.parse_args()
    try:
        send_report_email(mode=args.mode)
        return 0
    except Exception as exc:
        logger.error("Error enviando correo: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

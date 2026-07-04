"""
Integracion E2B: ejecuta codigo Python quant en un sandbox efimero.

Uso tipico: tras la sintesis, pedimos a Opus que genere un script de backtest
ad-hoc (p.ej. simular una estrategia de pares) y lo ejecutamos aqui aislado.

Tambien util para:
- Optimizacion de portfolio (mean-variance).
- Monte Carlo sobre los retornos historicos de los picks.
- Validacion de hipotesis sin tocar la maquina anfitriona.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SandboxResult:
    success: bool
    stdout: str
    stderr: str
    artifacts: list[str]  # rutas a ficheros generados dentro del sandbox
    error: Optional[str] = None


def is_available() -> bool:
    """Comprueba si E2B esta listo (key configurada)."""
    key = os.getenv("E2B_API_KEY", "")
    return bool(key and not key.upper().startswith("REEMPLAZAR"))


def run_quant_code(
    code: str,
    timeout_s: int = 60,
    install_packages: Optional[list[str]] = None,
) -> SandboxResult:
    """
    Ejecuta `code` Python en un sandbox E2B.
    Si E2B no esta configurado, devuelve un SandboxResult con error.
    """
    if not is_available():
        return SandboxResult(
            success=False,
            stdout="",
            stderr="",
            artifacts=[],
            error="E2B_API_KEY no configurado",
        )

    try:
        # Import perezoso: e2b puede no estar instalado en CI minimal
        from e2b_code_interpreter import Sandbox  # type: ignore
    except ImportError as exc:
        return SandboxResult(
            success=False,
            stdout="",
            stderr="",
            artifacts=[],
            error=f"e2b_code_interpreter no instalado: {exc}",
        )

    try:
        with Sandbox(timeout=timeout_s) as sandbox:
            if install_packages:
                pip_cmd = "pip install -q " + " ".join(install_packages)
                sandbox.commands.run(pip_cmd, timeout=120)

            execution = sandbox.run_code(code)

            stdout = "\n".join(execution.logs.stdout) if execution.logs else ""
            stderr = "\n".join(execution.logs.stderr) if execution.logs else ""

            # Recoger artefactos basicos (.png, .csv) si existen
            artifacts: list[str] = []
            for result in execution.results or []:
                if hasattr(result, "png") and result.png:
                    artifacts.append("chart.png")
                if hasattr(result, "text") and result.text:
                    stdout += "\n" + result.text

            return SandboxResult(
                success=execution.error is None,
                stdout=stdout,
                stderr=stderr,
                artifacts=artifacts,
                error=str(execution.error) if execution.error else None,
            )

    except Exception as exc:
        logger.exception("E2B sandbox failed")
        return SandboxResult(
            success=False,
            stdout="",
            stderr="",
            artifacts=[],
            error=str(exc),
        )


def quick_portfolio_optimization(
    tickers: list[str],
    lookback_days: int = 90,
    *,
    max_position_pct: float = 25.0,
) -> SandboxResult:
    """
    Optimizacion mean-variance simple usando solo pandas y yfinance dentro del
    sandbox. Util para sugerir pesos al usuario tras el ranking.

    Aplica un cap de posicion maxima (default 25%) -- alineado con la filosofia
    scout de no concentrar mas de ~5% por idea inicial pero permitir hasta 25%
    si el optimizador lo recomienda y hay solo 4-5 tickers.

    El optimizador es minimum-variance (sin short) con post-processing de
    redistribucion del exceso si alguna posicion supera el cap.
    """
    code = f"""
import yfinance as yf
import pandas as pd
import numpy as np

tickers = {tickers!r}
max_pos = {max_position_pct} / 100.0

data = yf.download(tickers, period='{lookback_days}d', auto_adjust=True, progress=False)["Close"]

if isinstance(data, pd.Series):
    # Un solo ticker: forzamos el nombre de columna al ticker (yfinance la
    # llamaria 'Close') para no perder la etiqueta.
    data = data.to_frame(name=tickers[0])

# IMPORTANTE: yf.download ORDENA las columnas alfabeticamente, no segun la
# lista `tickers`, y ademas puede descartar tickers sin datos. A partir de
# aqui usamos SIEMPRE el orden real de columnas (`cols`) para que pesos y
# retornos queden alineados con el ticker correcto.
data = data.dropna(axis=1, how="all")
rets = data.pct_change().dropna()
cols = list(rets.columns)
n = len(cols)

mu = rets.mean() * 252       # retorno esperado anualizado (orden = cols)
cov = rets.cov() * 252       # covarianza anualizada (orden = cols)

# Optimizador minimum-variance (closed form, sin short)
inv_cov = np.linalg.pinv(cov.values)
ones = np.ones(n)
weights = inv_cov @ ones
weights = np.clip(weights, 0, None)
weights = weights / weights.sum() if weights.sum() > 0 else ones / n

# Cap de posicion maxima (redistribuye exceso al resto, iterativo)
for _ in range(50):
    over = weights > max_pos
    if not over.any():
        break
    excess = (weights[over] - max_pos).sum()
    weights[over] = max_pos
    under_mask = ~over & (weights > 0)
    if under_mask.sum() > 0:
        weights[under_mask] += excess / under_mask.sum()
    else:
        break
weights = weights / weights.sum() if weights.sum() > 0 else weights

result = pd.DataFrame({{
    "ticker": cols,
    "weight_pct": [round(w * 100, 2) for w in weights],
    "expected_return_pct": [round(m * 100, 2) for m in mu.values],
}})
print(result.sort_values("weight_pct", ascending=False).to_string(index=False))
print()
port_return = float(weights @ mu.values)
port_vol = float(np.sqrt(weights @ cov.values @ weights))
sharpe = port_return / port_vol if port_vol > 0 else 0
print(f"Portfolio return: {{port_return*100:.2f}}%")
print(f"Portfolio vol:    {{port_vol*100:.2f}}%")
print(f"Sharpe (rf=0):    {{sharpe:.2f}}")
print(f"Max position:     {{max(weights)*100:.2f}}% (cap {{max_pos*100:.0f}}%)")
"""
    return run_quant_code(code, timeout_s=90, install_packages=["yfinance", "pandas", "numpy"])

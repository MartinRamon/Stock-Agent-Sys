# =============================================================
# run_weekly.ps1 - wrapper para la Tarea programada de Windows.
#
# Ejecuta el pipeline de forma DESATENDIDA: se asegura de que Docker y el proxy
# LiteLLM esten arriba antes de lanzar `main.py run`. Registrado via schtasks
# para correr los lunes a las 09:00 (ver README / la seccion de scheduler).
#
# Todo lo relevante queda logueado en outputs\scheduled_run_YYYYMMDD_HHmm.log
# (los .log estan gitignoreados). Aborta con codigo != 0 si Docker o el proxy
# no arrancan, para que la Tarea marque el fallo en su historial.
# =============================================================
$ErrorActionPreference = "Continue"

# Raiz del proyecto = carpeta padre de scripts\
$proj = Split-Path -Parent $PSScriptRoot
Set-Location $proj

$log = Join-Path $proj ("outputs\scheduled_run_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
function Log($m) { "$((Get-Date).ToString('u'))  $m" | Tee-Object -FilePath $log -Append }

Log "=== Run semanal iniciado ==="

# --- 1. Motor de Docker ---
$dockerOk = $false
try { docker version --format '{{.Server.Version}}' *> $null; if ($LASTEXITCODE -eq 0) { $dockerOk = $true } } catch {}
if (-not $dockerOk) {
    Log "Docker no responde; lanzando Docker Desktop..."
    $exe = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (Test-Path $exe) { Start-Process $exe } else { Log "AVISO: no encuentro Docker Desktop en la ruta estandar" }
    $deadline = (Get-Date).AddMinutes(4)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 10
        try { docker version --format '{{.Server.Version}}' *> $null; if ($LASTEXITCODE -eq 0) { $dockerOk = $true; break } } catch {}
    }
}
if (-not $dockerOk) { Log "ERROR: el motor de Docker no arranco en 4 min. Abortando."; exit 1 }
Log "Docker engine OK"

# --- 2. Proxy LiteLLM ---
docker start stock-agent-litellm *> $null
$proxyOk = $false
$deadline = (Get-Date).AddMinutes(2)
while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-WebRequest "http://localhost:4000/health/liveliness" -TimeoutSec 5 -UseBasicParsing
        if ($r.StatusCode -eq 200) { $proxyOk = $true; break }
    } catch {}
    Start-Sleep -Seconds 5
}
if (-not $proxyOk) { Log "ERROR: el proxy LiteLLM no responde en :4000. Abortando."; exit 1 }
Log "Proxy LiteLLM OK"

# --- 3. Pipeline ---
Log "Ejecutando main.py run..."
$env:PYTHONIOENCODING = "utf-8"
& "$proj\.venv\Scripts\python.exe" main.py run *>> $log
$code = $LASTEXITCODE
Log "=== Run semanal terminado (exit $code) ==="
exit $code

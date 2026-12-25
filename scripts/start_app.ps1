# Starts the ComplianceGPT API and chat UI, each in its own window.
# Usage (from anywhere):  powershell -ExecutionPolicy Bypass -File scripts\start_app.ps1
#
# The API listens on API_PORT from .env (default 8010); the chat UI opens at
# http://localhost:8501 once both are up. Close the two windows to stop them.

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root "venv\Scripts\python.exe"
$streamlit = Join-Path $root "venv\Scripts\streamlit.exe"

if (-not (Test-Path $python)) {
    Write-Error "No virtualenv at $root\venv - create it and run: pip install -r requirements.txt"
    exit 1
}

$env:PYTHONIOENCODING = "utf-8"
# Through "cmd /k" so a window stays open (showing the error) if a process exits.
Start-Process -FilePath "cmd.exe" -ArgumentList "/k", "title ComplianceGPT API && `"$python`" api\main.py" -WorkingDirectory $root
Start-Process -FilePath "cmd.exe" -ArgumentList "/k", "title ComplianceGPT UI && `"$streamlit`" run frontend\app.py" -WorkingDirectory $root
Write-Host "Starting... the API takes ~30 s to load the search model. Chat UI: http://localhost:8501"

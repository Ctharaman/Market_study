$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Streamlit is already running on http://localhost:8501 (skipping duplicate launch to prevent broker API rate limits)." -ForegroundColor Yellow
    Start-Process "http://localhost:8501"
    exit 0
}
& ".\.venv\Scripts\python.exe" -m streamlit run ".\main_app.py" --server.port 8501

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
& ".\.venv\Scripts\python.exe" -m streamlit run ".\main_app.py"

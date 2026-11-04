$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
& ".\.venv\Scripts\streamlit.exe" run ".\main_app.py"

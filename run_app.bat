@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel%==0 (
    echo Streamlit is already running on http://localhost:8501 - skipping duplicate launch to prevent broker API rate limits.
    start "" http://localhost:8501
    pause
    exit /b 0
)
call .venv\Scripts\activate.bat
python -m streamlit run main_app.py --server.port 8501 --server.headless false
pause

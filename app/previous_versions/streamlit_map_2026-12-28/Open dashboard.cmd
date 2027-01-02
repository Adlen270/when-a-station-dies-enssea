@echo off
cd /d "%~dp0"
curl.exe --silent --fail --max-time 2 http://127.0.0.1:8501/_stcore/health >nul 2>&1
if not errorlevel 1 (
    start "" "http://127.0.0.1:8501"
    exit /b 0
)
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment is missing. See app\README.md for setup.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app\app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false
if errorlevel 1 pause

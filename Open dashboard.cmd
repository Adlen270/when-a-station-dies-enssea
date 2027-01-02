@echo off
title When a Station Dies
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   The project's Python environment is missing. See app\README.md, "Open it".
    echo.
    pause
    exit /b 1
)
set again=
set /a restarts=0

:start
".venv\Scripts\python.exe" app\app.py %* %again%
if %errorlevel% EQU 0 exit /b
rem Ctrl+C
if %errorlevel% EQU -1073741510 exit /b
if %errorlevel% GTR 0 goto failed

rem A negative code means Windows ended the program, usually because memory ran out.
rem Started again on the same address, it serves the page that is still open.
set /a restarts+=1
if %restarts% GTR 5 goto failed
echo   The explorer stopped, probably because this PC ran out of memory. Starting it again...
set again=--no-browser
timeout /t 1 /nobreak >nul
goto start

:failed
pause

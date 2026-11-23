@echo off
title Crypto Trading Bot - Argon 4 Engine (AFK Keep-Awake Active)
cd /d %~dp0
if not exist venv (
    echo [INFO] Creating Python virtual environment...
    python -m venv venv
    call venv\Scripts\activate
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate
)
echo [INFO] Launching Bot ^& Web Dashboard on http://127.0.0.1:8000 ...
echo [INFO] Windows AFK Keep-Awake is enabled inside bot.py so your PC will not sleep overnight.
start http://127.0.0.1:8000
:botloop
python bot.py
if %ERRORLEVEL% NEQ 0 (
    echo [WARN] Bot process exited with code %ERRORLEVEL%. Restarting in 3 seconds...
    timeout /t 3 /nobreak >nul
    goto botloop
)
pause

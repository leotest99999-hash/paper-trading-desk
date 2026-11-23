@echo off
title Deterministic Quant Lab ^& Paper Incubation (Crypto + US AI Stocks)
cd /d %~dp0
if not exist venv (
    echo [INFO] Creating Python virtual environment...
    python -m venv venv
    call venv\Scripts\activate
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate
)
echo [INFO] Launching Multi-Bot Paper Incubation Lab on http://127.0.0.1:8000 ...
start http://127.0.0.1:8000
:botloop
python bot.py
if %ERRORLEVEL% NEQ 0 (
    echo [WARN] Process exited with code %ERRORLEVEL%. Restarting in 3 seconds...
    timeout /t 3 /nobreak >nul
    goto botloop
)
pause

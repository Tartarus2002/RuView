@echo off
REM RuView Sensing Server launcher (run via Windows Task Scheduler at startup)
REM Auto-restarts the server if it crashes — keeps the apartment monitor alive.

setlocal
set RUVIEW_DIR=C:\Users\Tarik\repos\RuView
set LOG_DIR=%RUVIEW_DIR%\scripts
set LOG_FILE=%LOG_DIR%\sensing-server.log
set RESTART_LOG=%LOG_DIR%\sensing-server-restarts.log

cd /d "%RUVIEW_DIR%\rust-port\wifi-densepose-rs"

:loop
echo [%date% %time%] Starting sensing-server >> "%RESTART_LOG%"
"target\release\sensing-server.exe" --bind-addr 0.0.0.0 --udp-port 5005 --http-port 3000 --ws-port 8765 --ui-path ../../ui --source esp32 1>"%LOG_FILE%" 2>&1
echo [%date% %time%] Server exited with code %errorlevel% — restarting in 5s >> "%RESTART_LOG%"
timeout /t 5 /nobreak >nul
goto loop

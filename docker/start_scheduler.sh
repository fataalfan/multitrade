#!/usr/bin/env bash
set -euo pipefail

export WINEPREFIX="${WINEPREFIX:-/mt5/wineprefix}"
export WINEARCH=win64
export WINEDEBUG=-all
export WINEDLLOVERRIDES="mscoree,mshtml="
export DISPLAY=:99

MT5_EXE="${WINEPREFIX}/drive_c/Program Files/MetaTrader 5/terminal64.exe"
WIN_PY="C:\\Program Files\\Python310\\python.exe"

# Wait until MT5 is installed and running
while [ ! -f "${MT5_EXE}" ] || ! pgrep -f "terminal64.exe" >/dev/null 2>&1; do
    echo "[scheduler] Menunggu MetaTrader 5 (terminal64.exe) aktif..."
    sleep 6
done

echo "[scheduler] MT5 terdeteksi berjalan. Menunggu 10 detik untuk inisialisasi IPC..."
sleep 10

cd /app
exec wine "${WIN_PY}" C:\\app\\main.py run-scheduler

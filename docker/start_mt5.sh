#!/usr/bin/env bash
set -euo pipefail

export WINEPREFIX="${WINEPREFIX:-/mt5/wineprefix}"
export WINEARCH=win64
export WINEDEBUG=-all
export WINEDLLOVERRIDES="mscoree,mshtml="
export DISPLAY=:99

MT5_EXE="${WINEPREFIX}/drive_c/Program Files/MetaTrader 5/terminal64.exe"
CUSTOM_SETUP="/app/mt5_installer/mt5setup.exe"
DL_SETUP="/mt5/mt5setup.exe"

# Wait for Xvfb display to be ready
for _ in $(seq 1 30); do
    if [ -e /tmp/.X11-unix/X99 ]; then
        break
    fi
    sleep 1
done

if [ ! -f "${MT5_EXE}" ]; then
    echo "[mt5] terminal64.exe belum terinstall."
    if [ -f "${CUSTOM_SETUP}" ]; then
        echo "[mt5] Menggunakan installer broker dari ${CUSTOM_SETUP}..."
        INSTALLER="${CUSTOM_SETUP}"
    else
        if [ ! -f "${DL_SETUP}" ]; then
            echo "[mt5] Mengunduh installer MetaTrader 5..."
            wget -q "https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe" -O "${DL_SETUP}"
        fi
        INSTALLER="${DL_SETUP}"
    fi
    echo "[mt5] Membuka installer MT5 di desktop noVNC (akses lewat SSH tunnel port 6080)..."
    wine "${INSTALLER}" || true
    # Wait until user finishes installation in noVNC
    while [ ! -f "${MT5_EXE}" ]; do
        sleep 5
    done
    echo "[mt5] Instalasi MT5 selesai! Menjalankan terminal64.exe..."
fi

exec wine "${MT5_EXE}"

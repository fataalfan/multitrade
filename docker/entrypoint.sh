#!/usr/bin/env bash
set -euo pipefail

export WINEPREFIX="${WINEPREFIX:-/mt5/wineprefix}"
export WINEARCH=win64
export WINEDEBUG=-all
export WINEDLLOVERRIDES="mscoree,mshtml="
export DISPLAY=:99

mkdir -p /mt5 /app/data /app/skills /app/mt5_installer /var/log/supervisor

# Seed or refresh persistent Wine prefix if MT5 is not installed yet and Wine version changed
MT5_EXE="${WINEPREFIX}/drive_c/Program Files/MetaTrader 5/terminal64.exe"
NEED_SEED=0
if [ ! -f "${WINEPREFIX}/drive_c/Program Files/Python310/python.exe" ]; then
    NEED_SEED=1
elif [ ! -f "${MT5_EXE}" ] && ! cmp -s /opt/wineprefix-template/.wine-version "${WINEPREFIX}/.wine-version" 2>/dev/null; then
    echo "[entrypoint] Memperbarui Wine prefix ke versi baru ($(cat /opt/wineprefix-template/.wine-version))..."
    rm -rf "${WINEPREFIX}"
    NEED_SEED=1
fi

if [ "${NEED_SEED}" = "1" ]; then
    echo "[entrypoint] Menyalin template Wine + Windows Python ke volume persisten ${WINEPREFIX}..."
    mkdir -p "${WINEPREFIX}"
    cp -a /opt/wineprefix-template/. "${WINEPREFIX}/"
fi

# Refresh C:\app -> /app symlink so Windows Python accesses mounted code, data, skills, and .env
rm -rf "${WINEPREFIX}/drive_c/app"
ln -s /app "${WINEPREFIX}/drive_c/app"

# Optional VNC password file (default: mt5setup if VNC_PASSWORD not set)
VNC_PASS="${VNC_PASSWORD:-mt5setup}"
mkdir -p /root/.vnc
x11vnc -storepasswd "${VNC_PASS}" /root/.vnc/passwd >/dev/null 2>&1 || true

echo "[entrypoint] Memulai Supervisor (Xvfb, noVNC, MT5 Terminal, Web Dashboard, Scheduler)..."
exec /usr/bin/supervisord -n -c /etc/supervisor/supervisord.conf

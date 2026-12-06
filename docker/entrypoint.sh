#!/usr/bin/env bash
set -euo pipefail

export WINEPREFIX="${WINEPREFIX:-/mt5/wineprefix}"
export WINEARCH=win64
export WINEDEBUG=-all
export WINEDLLOVERRIDES="mscoree,mshtml="
export DISPLAY=:99

mkdir -p /mt5 /app/data /app/skills /app/mt5_installer /var/log/supervisor

# Seed persistent Wine prefix from image template on first run
if [ ! -f "${WINEPREFIX}/drive_c/Program Files/Python310/python.exe" ]; then
    echo "[entrypoint] First boot: menyalin template Wine + Windows Python ke volume persisten ${WINEPREFIX}..."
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

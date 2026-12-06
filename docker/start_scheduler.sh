#!/usr/bin/env bash
set -euo pipefail

MT5_HOST="${MT5_RPYC_HOST:-mt5}"
MT5_PORT="${MT5_RPYC_PORT:-8001}"

echo "[scheduler] Menunggu MT5 RPyC bridge (${MT5_HOST}:${MT5_PORT}) siap..."
until python3 -c "import socket; s=socket.create_connection(('${MT5_HOST}', ${MT5_PORT}), timeout=2); s.close()" >/dev/null 2>&1; do
    sleep 5
done

echo "[scheduler] MT5 bridge aktif! Menjalankan scheduler bot..."
cd /app
exec /usr/local/bin/python3 /app/main.py run-scheduler

#!/bin/bash

mt5file='/config/.wine/drive_c/Program Files/MetaTrader 5/terminal64.exe'
WINEPREFIX='/config/.wine'
export WINEPREFIX
export WINEDEBUG='-all'
wine_executable="wine"
mt5server_port="8001"
MT5_CMD_OPTIONS="${MT5_CMD_OPTIONS:-}"
mono_url="https://dl.winehq.org/wine/wine-mono/10.3.0/wine-mono-10.3.0-x86.msi"
webview_url="https://msedge.sf.dl.delivery.mp.microsoft.com/filestreamingservice/files/f2910a1e-e5a6-4f17-b52d-7faf525d17f8/MicrosoftEdgeWebview2Setup.exe"
python_url="https://www.python.org/ftp/python/3.9.13/python-3.9.13-amd64.exe"
mt5setup_url="https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe"

echo "[mt5] Menggunakan Wine: $($wine_executable --version)"

# 0. Ensure prefix is initialized and configured for Windows 11 (official MetaQuotes 2026 spec)
echo "[mt5 0/7] Configuring Wine Staging prefix (Windows 11 mode)..."
WINEDLLOVERRIDES="mscoree,mshtml=d" $wine_executable wineboot -u >/dev/null 2>&1 || true
WINEDLLOVERRIDES="mscoree,mshtml=d" $wine_executable winecfg -v=win11 >/dev/null 2>&1 || true
WINEDLLOVERRIDES="mscoree,mshtml=d" $wine_executable reg add "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\AeDebug" /v Auto /t REG_SZ /d "0" /f >/dev/null 2>&1 || true
wineserver -w >/dev/null 2>&1 || true

# 1. Install Wine Mono if not present
if [ ! -e "/config/.wine/drive_c/windows/mono" ]; then
    echo "[mt5 1/7] Installing Wine Mono 10.3.0..."
    mkdir -p /config/.wine/drive_c
    curl -fsSL "$mono_url" -o /config/.wine/drive_c/mono.msi
    WINEDLLOVERRIDES=mscoree=d $wine_executable msiexec /i /config/.wine/drive_c/mono.msi /qn
    rm -f /config/.wine/drive_c/mono.msi
fi

# 2. Install Microsoft Edge WebView2 Runtime if missing (required by 2026 MetaQuotes script)
if [ ! -e "/config/.wine/drive_c/Program Files (x86)/Microsoft/EdgeWebView" ]; then
    echo "[mt5 2/7] Installing Microsoft Edge WebView2 Runtime..."
    if curl -fsSL "$webview_url" -o /tmp/webview2.exe; then
        $wine_executable /tmp/webview2.exe /silent /install >/dev/null 2>&1 || true
        rm -f /tmp/webview2.exe
        wineserver -w >/dev/null 2>&1 || true
    fi
fi

# 3. Install MetaTrader 5 silently if missing
if [ ! -e "$mt5file" ]; then
    echo "[mt5 3/7] Installing MetaTrader 5..."
    curl -fsSL "$mt5setup_url" -o /config/.wine/drive_c/mt5setup.exe
    $wine_executable "/config/.wine/drive_c/mt5setup.exe" "/auto"
    rm -f /config/.wine/drive_c/mt5setup.exe
fi

# 4. Start MetaTrader 5 terminal inside KasmVNC display
if [ -e "$mt5file" ]; then
    echo "[mt5 4/7] Starting MetaTrader 5 terminal64.exe..."
    $wine_executable "$mt5file" $MT5_CMD_OPTIONS &
else
    echo "[mt5 ERROR] terminal64.exe tidak ditemukan setelah instalasi!"
fi

# 5. Install Windows Python 3.9 inside Wine if missing
if ! $wine_executable python --version >/dev/null 2>&1; then
    echo "[mt5 5/7] Installing Windows Python 3.9.13 in Wine..."
    curl -fsSL "$python_url" -o /tmp/python-installer.exe
    $wine_executable /tmp/python-installer.exe /quiet InstallAllUsers=1 PrependPath=1
    rm -f /tmp/python-installer.exe
fi

# 6. Ensure MetaTrader5 and rpyc==6.0.2 are installed in Wine Python
echo "[mt5 6/7] Ensuring MetaTrader5 & rpyc==6.0.2 in Wine Python..."
$wine_executable python -m pip install --no-cache-dir --upgrade pip >/dev/null 2>&1 || true
$wine_executable python -m pip install --no-cache-dir "MetaTrader5>=5.0.45" "rpyc==6.0.2"

# 7. Keep Wine RPyC ThreadedServer running on port 8001
echo "[mt5 7/7] Starting Wine RPyC SlaveService bridge on 0.0.0.0:${mt5server_port}..."
while true; do
    $wine_executable python -c "from rpyc.utils.server import ThreadedServer; from rpyc.core import SlaveService; ThreadedServer(SlaveService, hostname='0.0.0.0', port=${mt5server_port}, protocol_config={'allow_all_attrs': True, 'allow_pickle': True}).start()" || true
    echo "[mt5] RPyC bridge berhenti, restart dalam 3 detik..."
    sleep 3
done

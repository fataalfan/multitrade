FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    WINEARCH=win64 \
    WINEPREFIX=/opt/wineprefix-template \
    WINEDEBUG=-all \
    WINEDLLOVERRIDES="mscoree,mshtml=" \
    DISPLAY=:99 \
    PYTHON_WIN_VERSION=3.10.11

# 1. System tools, Xvfb (+ xauth), VNC/noVNC, Supervisor, winbind, unzip, and WineHQ Stable
RUN dpkg --add-architecture i386 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        wget \
        unzip \
        gnupg2 \
        software-properties-common \
        xvfb \
        xauth \
        x11vnc \
        fluxbox \
        novnc \
        websockify \
        supervisor \
        cabextract \
        winbind \
        procps \
        tini \
    && mkdir -pm755 /etc/apt/keyrings \
    && wget -qO /etc/apt/keyrings/winehq-archive.key https://dl.winehq.org/wine-builds/winehq.key \
    && wget -qNP /etc/apt/sources.list.d/ https://dl.winehq.org/wine-builds/ubuntu/dists/jammy/winehq-jammy.sources \
    && apt-get update \
    && apt-get install -y --install-recommends \
        winehq-stable=9.0.0.0~jammy-1 \
        wine-stable=9.0.0.0~jammy-1 \
        wine-stable-amd64=9.0.0.0~jammy-1 \
        wine-stable-i386=9.0.0.0~jammy-1 \
    && apt-mark hold winehq-stable wine-stable wine-stable-amd64 wine-stable-i386 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt

# 2. Initialize 64-bit Windows 10 Wine 9.0 prefix headlessly (avoids MT5 Wine 11 VMProtect false debugger trigger)
RUN mkdir -p /opt/wineprefix-template /mt5 /app/data /app/skills /app/mt5_installer \
    && xvfb-run -a wineboot --init \
    && wineserver -w \
    && xvfb-run -a wine reg add "HKCU\\Software\\Wine" /v Version /t REG_SZ /d win10 /f \
    && xvfb-run -a wine reg add "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\AeDebug" /v Auto /t REG_SZ /d 0 /f \
    && wineserver -w \
    && wine --version > /opt/wineprefix-template/.wine-version

# 3. Install official Windows Python 3.10.11 via NuGet ZIP (no GUI installer) + pip + requirements
RUN curl -fsSL "https://www.nuget.org/api/v2/package/python/${PYTHON_WIN_VERSION}" -o /tmp/python.nupkg \
    && unzip -q /tmp/python.nupkg -d /tmp/py-nupkg \
    && mkdir -p "${WINEPREFIX}/drive_c/Program Files/Python310" \
    && cp -r /tmp/py-nupkg/tools/. "${WINEPREFIX}/drive_c/Program Files/Python310/" \
    && rm -rf /tmp/python.nupkg /tmp/py-nupkg \
    && curl -fsSL "https://bootstrap.pypa.io/get-pip.py" -o "${WINEPREFIX}/drive_c/get-pip.py" \
    && xvfb-run -a wine "C:\\Program Files\\Python310\\python.exe" "C:\\get-pip.py" --no-warn-script-location \
    && rm -f "${WINEPREFIX}/drive_c/get-pip.py" \
    && xvfb-run -a wine "C:\\Program Files\\Python310\\python.exe" -m pip install --no-cache-dir -r /app/requirements.txt \
    && wineserver -w

# 4. Copy bot application & container startup scripts
COPY . /app
COPY docker/supervisord.conf /etc/supervisor/conf.d/mt5bot.conf
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/start_mt5.sh /usr/local/bin/start_mt5.sh
COPY docker/start_scheduler.sh /usr/local/bin/start_scheduler.sh

RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh /usr/local/bin/start_mt5.sh /usr/local/bin/start_scheduler.sh \
    && chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/start_mt5.sh /usr/local/bin/start_scheduler.sh

ARG BOT_VERSION=1.0.0
ENV WINEPREFIX=/mt5/wineprefix \
    WINEDLLOVERRIDES="mscoree,mshtml=" \
    BOT_VERSION=${BOT_VERSION}

EXPOSE 8000 6080

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]

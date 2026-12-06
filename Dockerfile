FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    WINEARCH=win64 \
    WINEPREFIX=/opt/wineprefix-template \
    WINEDEBUG=-all \
    DISPLAY=:99 \
    PYTHON_WIN_VERSION=3.10.11

# 1. System tools, Xvfb, VNC/noVNC, Supervisor, and WineHQ Stable
RUN dpkg --add-architecture i386 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        wget \
        gnupg2 \
        software-properties-common \
        xvfb \
        x11vnc \
        fluxbox \
        novnc \
        websockify \
        supervisor \
        cabextract \
        procps \
        tini \
    && mkdir -pm755 /etc/apt/keyrings \
    && wget -O /etc/apt/keyrings/winehq-archive.key https://dl.winehq.org/wine-builds/winehq.key \
    && wget -NP /etc/apt/sources.list.d/ https://dl.winehq.org/wine-builds/ubuntu/dists/jammy/winehq-jammy.sources \
    && apt-get update \
    && apt-get install -y --install-recommends winehq-stable \
    && rm -rf /var/lib/apt/lists/*

# 2. Initialize 64-bit Windows 10 Wine prefix + Install Windows Python 3.10 (required by MetaTrader5 package)
WORKDIR /app
COPY requirements.txt /app/requirements.txt

RUN mkdir -p /opt/wineprefix-template /mt5 /app/data /app/skills /app/mt5_installer \
    && xvfb-run -a wineboot --init \
    && wineserver -w \
    && wine reg add "HKCU\\Software\\Wine" /v Version /t REG_SZ /d win10 /f \
    && wineserver -w \
    && wget -q "https://www.python.org/ftp/python/${PYTHON_WIN_VERSION}/python-${PYTHON_WIN_VERSION}-amd64.exe" -O /tmp/python-installer.exe \
    && xvfb-run -a wine /tmp/python-installer.exe /quiet InstallAllUsers=1 PrependPath=1 Include_test=0 SimpleInstall=1 \
    && wineserver -w \
    && rm -f /tmp/python-installer.exe \
    && xvfb-run -a wine "C:\\Program Files\\Python310\\python.exe" -m pip install --upgrade pip \
    && xvfb-run -a wine "C:\\Program Files\\Python310\\python.exe" -m pip install --no-cache-dir -r /app/requirements.txt \
    && wineserver -w

# 3. Copy bot application & container startup scripts
COPY . /app
COPY docker/supervisord.conf /etc/supervisor/conf.d/mt5bot.conf
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/start_mt5.sh /usr/local/bin/start_mt5.sh
COPY docker/start_scheduler.sh /usr/local/bin/start_scheduler.sh

RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh /usr/local/bin/start_mt5.sh /usr/local/bin/start_scheduler.sh \
    && chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/start_mt5.sh /usr/local/bin/start_scheduler.sh

ARG BOT_VERSION=1.0.0
ENV WINEPREFIX=/mt5/wineprefix \
    BOT_VERSION=${BOT_VERSION}

EXPOSE 8000 6080

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]

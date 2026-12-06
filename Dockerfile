FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        supervisor \
        tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY . /app
COPY docker/supervisord.conf /etc/supervisor/conf.d/mt5bot.conf
COPY docker/start_scheduler.sh /usr/local/bin/start_scheduler.sh

RUN mkdir -p /app/data /app/skills /var/log/supervisor \
    && sed -i 's/\r$//' /usr/local/bin/start_scheduler.sh \
    && chmod +x /usr/local/bin/start_scheduler.sh

ARG BOT_VERSION=1.0.0
ENV BOT_VERSION=${BOT_VERSION} \
    MT5_RPYC_HOST=mt5 \
    MT5_RPYC_PORT=8001

EXPOSE 8000

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/usr/bin/supervisord", "-n", "-c", "/etc/supervisor/supervisord.conf"]

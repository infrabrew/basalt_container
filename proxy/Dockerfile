# syntax=docker/dockerfile:1

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PROXY_HOST=0.0.0.0 \
    PROXY_PORT=8081

WORKDIR /app

# Create a dedicated unprivileged runtime user
RUN groupadd --gid 10001 proxyuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin proxyuser

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Keep application source root-owned and read-only for the runtime user
COPY --chmod=0444 config.py optimizer.py main.py /app/

USER proxyuser

EXPOSE 8081

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; p = os.getenv('PROXY_PORT', '8081'); opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); opener.open(f'http://127.0.0.1:{p}/proxy/health', timeout=3)"]

CMD ["python", "main.py"]

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JARVIS_HOST=0.0.0.0 \
    JARVIS_PORT=8765 \
    JARVIS_DATA_DIR=/data \
    JARVIS_ALLOWED_DIR=/workspace \
    JARVIS_IMAGE_OUTPUT_DIR=/outputs/images

WORKDIR /app

COPY requirements.txt requirements-hud.txt ./
RUN python -m pip install --no-cache-dir -r requirements-hud.txt

COPY . .

RUN groupadd --system jarvis \
    && useradd --system --gid jarvis --home-dir /app --no-create-home jarvis \
    && mkdir -p /data /workspace /outputs/images \
    && chown -R jarvis:jarvis /app /data /workspace /outputs

USER jarvis

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/state', timeout=3)" || exit 1

CMD ["python", "main.py", "--web"]

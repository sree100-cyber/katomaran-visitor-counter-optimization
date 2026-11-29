FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app --create-home app \
    && mkdir -p /app/out /app/uploads

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/download_models.py scripts/download_models.py
COPY --chown=app:app models ./models
RUN python scripts/download_models.py && chown -R app:app /app/models

COPY --chown=app:app config.json run.py dashboard.py ./
COPY --chown=app:app vcount ./vcount
COPY --chown=app:app dashboard ./dashboard
RUN chown -R app:app /app/out /app/uploads

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('DASHBOARD_PORT') or os.environ.get('PORT') or '8000'; urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=3).close()"

CMD ["python", "dashboard.py"]

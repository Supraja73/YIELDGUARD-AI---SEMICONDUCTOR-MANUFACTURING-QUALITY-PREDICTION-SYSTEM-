# YieldGuard API image. Models and data are NOT baked in: mount ./backend/artifacts read-only at /app/artifacts.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY yieldguard_ml ./yieldguard_ml
COPY migrations ./migrations
COPY alembic.ini .

RUN useradd --create-home --uid 10001 yieldguard && mkdir -p /app/artifacts /app/data && chown -R yieldguard /app
USER yieldguard

ENV YG_ARTIFACT_DIR=/app/artifacts YG_DATA_DIR=/app/data
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2).status == 200 else 1)"

# Apply migrations, then serve. The migration step needs DATABASE_URL.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]

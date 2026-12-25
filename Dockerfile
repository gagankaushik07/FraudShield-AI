# ============================================================
# Stage 1: Build React frontend
# ============================================================
FROM node:22-bookworm-slim AS frontend-build

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build


# ============================================================
# Stage 2: Python API + production frontend
# ============================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements-render.lock /app/backend/requirements-render.lock

RUN pip install --no-cache-dir \
    -r /app/backend/requirements-render.lock

COPY backend/ /app/backend/

COPY deployment/assets/ /app/deployment/assets/

COPY --from=frontend-build \
    /app/frontend/dist/ \
    /app/frontend/dist/

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --proxy-headers --forwarded-allow-ips=127.0.0.1,::1 --limit-concurrency 32 --timeout-keep-alive 5 --no-access-log"]

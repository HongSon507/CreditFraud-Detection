# syntax=docker/dockerfile:1
#
# Multi-stage build with 2 targets (dependencies read from pyproject.toml):
#   serve (default) : FastAPI + ONNX Runtime + NumPy (lightweight, no sklearn/scipy/pandas/MLflow)
#   train           : preprocessing, training, ONNX export, MLflow tracking
#
#   docker build -t credit-fraud:serve .
#   docker build -t credit-fraud:train --target train .

ARG PYTHON_IMAGE=python:3.14-slim

# --------------------------------------------------------------------------- #
# Base runtime: as small as possible, no extra system packages for serve
# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS runtime-base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# --------------------------------------------------------------------------- #
# Builders: install dependencies from pyproject.toml into /opt/venv, strip tests/pip
# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS builder-base
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /tmp/build
COPY pyproject.toml ./
# Stub src/ so the dependency layer stays cached when only src/ changes
RUN mkdir -p src && touch src/__init__.py

FROM builder-base AS builder-serve
RUN pip install . \
    && pip uninstall -y credit-fraud-detection pip \
    && find /opt/venv -type d \( -name "tests" -o -name "test" -o -name "__pycache__" \) -exec rm -rf {} +

FROM builder-base AS builder-train
RUN pip install ".[train]" \
    && pip uninstall -y credit-fraud-detection pip \
    && find /opt/venv -type d \( -name "tests" -o -name "test" -o -name "__pycache__" \) -exec rm -rf {} +

# --------------------------------------------------------------------------- #
# Target: train
#   MLflow in the container uses its own store (not the host mlflow.db, whose
#   artifact paths point to host locations).
#   docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" \
#       -v "${PWD}/mlflow-docker:/app/mlflow" credit-fraud:train
#   With an MLflow server: add -e MLFLOW_TRACKING_URI=http://<host>:5000
#   On Linux/CI with UID != 1000: add --user "$(id -u):$(id -g)" for writable mounts
# --------------------------------------------------------------------------- #
FROM runtime-base AS train
# libgomp1 (OpenMP) is only needed by LightGBM at training time
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder-train /opt/venv /opt/venv
COPY src/ ./src/
ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow/mlflow.db \
    MLFLOW_DISABLE_AGENT_HINT=1
RUN mkdir -p /app/mlflow /app/models /app/data && chown -R app:app /app
USER app
CMD ["python", "-m", "src.train", "--artifact-location", "/app/mlflow/mlruns"]

# --------------------------------------------------------------------------- #
# Target: serve (default, must stay last)
#   docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" credit-fraud:serve
# --------------------------------------------------------------------------- #
FROM runtime-base AS serve
COPY --from=builder-serve /opt/venv /opt/venv
# API code only; no sklearn, scipy, pandas, lightgbm or MLflow needed.
COPY src/__init__.py src/serve.py ./src/
RUN mkdir -p /app/models && chown -R app:app /app
ENV MODEL_DIR=/app/models \
    PORT=8000
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request,sys; port=os.environ.get('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4).status == 200 else 1)"]
CMD ["sh", "-c", "exec uvicorn src.serve:app --host 0.0.0.0 --port ${PORT:-8000}"]

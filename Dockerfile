FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/model-cache/huggingface \
    OMP_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        libstdc++6 \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch to avoid CUDA dependencies.
RUN python -m pip install --no-cache-dir \
    torch==2.15.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements-docker.txt .

RUN python -m pip install --no-cache-dir \
    -r requirements-docker.txt && \
    python -m pip check

COPY src/ ./src/

RUN mkdir -p /model-cache && \
    useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /app /model-cache

USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

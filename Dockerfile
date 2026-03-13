# Hausa Ultravox LLM Server - vLLM + Whisper
# Requires 2 GPUs (tensor_parallel_size=2). Models downloaded at runtime; cache on PVC.
# Uses uv for Python and dependency installation.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# System deps only (no apt Python; uv will provide Python 3.12)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    git \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy project and install with uv sync (creates .venv, uses uv.lock)
COPY pyproject.toml uv.lock hausa_llm_server.py ./
ENV UV_PYTHON=3.12
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Ensure hf_transfer is available for fast Hugging Face downloads
RUN pip install --no-cache-dir hf_transfer

# HuggingFace / model cache (mount PVC here in k8s)
ENV HF_HOME=/app/model_cache
ENV TRANSFORMERS_CACHE=/app/model_cache
ENV HOST=0.0.0.0
ENV PORT=8000

RUN mkdir -p /app/model_cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=30s --start-period=600s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "hausa_llm_server.py", "--host", "0.0.0.0", "--port", "8000"]

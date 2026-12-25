FROM python:3.12-slim-bookworm

ARG DEVICE=cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/home/transcriber/.cache/huggingface \
    HF_HUB_CACHE=/home/transcriber/.cache/huggingface/hub \
    HF_HUB_DISABLE_SHARED_BLOBS=1 \
    HF_XET_HIGH_PERFORMANCE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && pip install --upgrade pip \
    && pip install \
        "fastapi>=0.115.0,<1.0.0" \
        "uvicorn[standard]>=0.32.0,<1.0.0" \
        "python-multipart>=0.0.12" \
        "pydantic-settings>=2.6.0" \
        "numpy>=1.26.0" \
        "onnx-asr[hub]>=0.13.0" \
        "faster-whisper>=1.1.1" \
        "lingua-language-detector>=2.0.2" \
        "huggingface-hub[hf-transfer]>=0.28.0" \
    && if [ "$DEVICE" = "cuda" ]; then \
        pip install \
            "onnxruntime-gpu[cuda,cudnn]==1.26.0" \
            "nvidia-cublas-cu12>=12.1,<13.0" \
        && find /opt/venv/lib -type d -path "*/nvidia/*/lib" > /etc/ld.so.conf.d/nvidia-pip.conf \
        && ldconfig; \
    else \
        pip install "onnxruntime>=1.20.0"; \
    fi

# UID/GID 1000 matches standard host & previous Speaches cache volume ownership.
RUN groupadd -g 1000 transcriber \
    && useradd -m -u 1000 -g 1000 -s /bin/bash transcriber \
    && mkdir -p /home/transcriber/.cache/huggingface/hub /app \
    && chown -R transcriber:transcriber /home/transcriber /app

WORKDIR /app
COPY --chown=transcriber:transcriber app /app/app

USER transcriber

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Build libtinyasr.so (dkaraush/tinyasr C-API) in an isolated Rust stage so the
# final Python runtime image carries zero Rust toolchain overhead.
FROM rust:1-slim-bookworm AS tinyasr-builder

ARG TINYASR_REPO=https://github.com/dkaraush/tinyasr.git
ARG TINYASR_REF=39021c5372df3d311c9968583c60331e03ab097b

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# Partial sparse checkout: dkaraush/tinyasr stores ~1.3 GB of model/demo assets in
# other directories, while building libtinyasr.so only needs Cargo.toml, src/, include/.
WORKDIR /src/tinyasr
RUN git init \
    && git remote add origin "${TINYASR_REPO}" \
    && git config core.sparseCheckout true \
    && printf '/Cargo.toml\n/src/\n/include/\n' > .git/info/sparse-checkout \
    && git fetch --depth 1 --filter=blob:none origin "${TINYASR_REF}" \
    && git checkout --detach FETCH_HEAD \
    && cargo build --release --features c-api \
    && mkdir -p /out \
    && cc -shared -o /out/libtinyasr.so \
        -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive \
        -lm -lpthread -ldl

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

COPY --from=tinyasr-builder /out/libtinyasr.so /usr/local/lib/libtinyasr.so

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    && ldconfig \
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

# logos-transcriber

Standalone, self-hosted Speech-to-Text (STT) server for **Logos** — supporting both **live audio stream transcription** (pause-aligned 16 kHz WAV chunks) and **batch recording transcription** via the OpenAI-compatible `/v1/audio/transcriptions` API.

Powered by **`onnx-asr`** (**NVIDIA Parakeet TDT 0.6B v3** + **Silero VAD** by default) with built-in **`faster-whisper`** fallback support, behind an Nginx reverse proxy that enforces `Authorization: Bearer <API_KEY>`.

## Why Parakeet TDT 0.6B v3 Instead of Whisper Large-v3?

- **Zero silence / noise hallucinations:** Unlike Whisper's seq2seq text decoder (which frequently hallucinates YouTube/fansub credits on background hum or silence), Parakeet uses an acoustic Token-and-Duration Transducer (TDT) paired with Silero VAD.
- **Mixed-language (`uk` / `ru` / `en`) utterances:** Detects language per VAD utterance across 25 European languages (`uk`, `ru`, `en`, `pl`, `de`, `fr`, `es`, etc.) with automatic punctuation, capitalization, and segment timestamps — avoiding Whisper's single-language-per-file lock.
- **10–30× faster inference:** Runs smoothly in INT8 (`~660 MB`) on CPU and blazingly fast in FP32 (`~2.5 GB` VRAM) on NVIDIA GPUs.

## Architecture

```text
logos-core ──(Bearer token over HTTP)──▶ proxy (nginx:8000) ──▶ asr (Parakeet TDT v3 / ONNX + Silero VAD + Faster-Whisper)
```

- `asr` is never exposed directly to the host network.
- `proxy` enforces `Authorization: Bearer <API_KEY>` on every route except `/health` and allows recording uploads up to `512 MB`.

## 1. Deploy on a Dedicated NVIDIA GPU Server (Recommended)

Prerequisites: Docker, Docker Compose, NVIDIA drivers, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
cp .env.example .env
```

Edit `.env`:
```env
TRANSCRIBER_BIND=127.0.0.1        # put behind Caddy/Nginx TLS, or bind to a VPN interface
TRANSCRIBER_PORT=8099
API_KEY=<generate with: openssl rand -hex 32>
ASR_MODEL=nvidia/parakeet-tdt-0.6b-v3
```

Start the GPU stack (pulls prebuilt `ghcr.io/logoscore/logos-transcriber:cuda`, or use `make build-gpu` to build locally) and download the model:
```bash
make up-gpu
make download-model
make test-smoke
```

### Prebuilt Docker Images

Published automatically to GHCR by GitHub Actions:
- **CPU**: `ghcr.io/logoscore/logos-transcriber:cpu` (also `:latest`)
- **NVIDIA GPU (CUDA)**: `ghcr.io/logoscore/logos-transcriber:cuda`

Use `make pull` / `make pull-gpu` to update to the latest published image, or `make build` / `make build-gpu` to build from source.

### Supported Models

| Model (`ASR_MODEL` / `TRANSCRIBER_MODEL`) | Engine | Size (CPU INT8 / GPU FP16) | Languages & Notes |
| :--- | :--- | :--- | :--- |
| **`nvidia/parakeet-tdt-0.6b-v3`** *(default)* | `onnx-asr` | ~660 MB / ~2.5 GB | **Recommended.** 25 European langs (`uk`, `ru`, `en`, `pl`, `de`, `fr`, ...), auto lang ID, punctuation, zero fansub hallucinations |
| `oruk/orukeet` | `onnx-asr` | ~660 MB (INT8) | Community 25-language fine-tune of Parakeet TDT 0.6B v3 |
| `nvidia/canary-1b-v2` | `onnx-asr` | ~1.1 GB / ~2.1 GB | 1B FastConformer+AED across 25 European langs (requires explicit `TRANSCRIBER_LANGUAGE`) |
| `Systran/faster-whisper-large-v2` | `faster-whisper` | ~1.6 GB / ~3.1 GB | 99+ languages; runs with `condition_on_previous_text=False` to curb hallucinations |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | `faster-whisper` | ~0.9 GB / ~1.6 GB | 99+ languages; fast 4-layer decoder Whisper Turbo |
| `TelegramMessenger/TinyASR/en-ru-uk` *(alias `tinyasr`)* | `tinyasr` | ~31 MiB (~46 MB RAM, CPU) | Ultra-lightweight INT4 pack (`en`, `ru`, `uk`) + `tinylid` + Silero VAD; any of the 38 packs on `TelegramMessenger/TinyASR` works via `tinyasr/<pack>` (GPL-3.0) |

> **TLS note:** When exposing `logos-transcriber` over a network, terminate TLS in front of `127.0.0.1:8099` (e.g. Caddy, Nginx, or Traefik) or place it on a private WireGuard/Tailscale network.

## 2. Wire `logos-core` to Your Transcriber

Add these variables to `logos-core/.env` and restart `core`:

```env
TRANSCRIBER_URL=https://transcriber.internal.example   # or http://logos-transcriber:8000 locally
TRANSCRIBER_API_KEY=<same API_KEY as above>
TRANSCRIBER_MODEL=nvidia/parakeet-tdt-0.6b-v3
# Optional ISO-639-1 language hint (leave empty for automatic per-utterance detection on Parakeet):
TRANSCRIBER_LANGUAGE=
```

## 3. Local CPU Testing with Local `logos-core`

```bash
cp -n .env.example .env
make up-logos        # builds and attaches logos-transcriber to logos-core_logos Docker network
make download-model  # downloads nvidia/parakeet-tdt-0.6b-v3 (INT8) + silero-vad
make test-smoke      # verifies /health, 401 auth, /v1/audio/transcriptions, and /v1/models
```

Point `logos-core/.env` at `TRANSCRIBER_URL=http://logos-transcriber:8000` with `TRANSCRIBER_API_KEY=dev-transcriber-key` and `TRANSCRIBER_MODEL=nvidia/parakeet-tdt-0.6b-v3`.

You can also test transcription against any local recording file:
```bash
./scripts/smoke-test.sh /path/to/recording.mp4
```

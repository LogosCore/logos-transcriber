# logos-transcriber

Standalone, self-hosted Speech-to-Text (STT) server for **Logos** — supporting both **live audio stream transcription** (pause-aligned 16 kHz WAV chunks) and **batch recording transcription** via the OpenAI-compatible `/v1/audio/transcriptions` API.

Powered by [Speaches](https://github.com/speaches-ai/speaches) (`faster-whisper` + built-in Silero VAD) behind an Nginx reverse proxy that enforces `Authorization: Bearer <API_KEY>` across both HTTP and WebSocket endpoints.

## Architecture

```text
logos-core ──(Bearer token over HTTP + WS)──▶ proxy (nginx:8000) ──▶ speaches (faster-whisper + Silero VAD)
```

- `speaches` is never exposed directly to the host network.
- `proxy` enforces `Authorization: Bearer <API_KEY>` on every route except `/health`, supports WebSocket upgrades with 1-hour idle timeouts, and allows recording uploads up to `512 MB`.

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
WHISPER_MODEL=deepdml/faster-whisper-large-v3-turbo-ct2
```

Start the GPU stack and download the model:
```bash
make up-gpu
make download-model
make test-smoke
```

### Model & GPU Sizing

| Model | VRAM (INT8/FP16) | Best For |
| :--- | :--- | :--- |
| `Systran/faster-whisper-small` | ~1 GB (or CPU) | Local CPU testing |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | ~2–3 GB | **Best GPU default** — fast (~30–50× real-time), strong multilingual accuracy |
| `Systran/faster-whisper-large-v3` | ~4–5 GB | Maximum accuracy on noisy microphones and Slavic/non-English speech |

> **TLS note:** When exposing `logos-transcriber` over a network, terminate TLS in front of `127.0.0.1:8099` (e.g. Caddy, Nginx, or Traefik) or place it on a private WireGuard/Tailscale network.

## 2. Wire `logos-core` to Your Transcriber

Add these variables to `logos-core/.env` and restart `core`:

```env
TRANSCRIBER_URL=https://transcriber.internal.example   # or http://logos-transcriber:8000 locally
TRANSCRIBER_API_KEY=<same API_KEY as above>
TRANSCRIBER_MODEL=deepdml/faster-whisper-large-v3-turbo-ct2
# Optional ISO-639-1 language hint (e.g. "uk", "en"); leave empty for auto-detect:
TRANSCRIBER_LANGUAGE=
```

## 3. Local CPU Testing with Local `logos-core`

```bash
cp -n .env.example .env
make up-logos        # attaches logos-transcriber to logos-core_logos Docker network
make test-smoke      # verifies /health, 401 auth, /v1/audio/transcriptions, and /v1/realtime
```

Point `logos-core/.env` at `TRANSCRIBER_URL=http://logos-transcriber:8000` with `TRANSCRIBER_API_KEY=dev-transcriber-key`.

You can also test transcription against any local recording file:
```bash
./scripts/smoke-test.sh /path/to/recording.mp4
```

# logos-transcriber

Standalone self-hosted Speech-to-Text (STT) API server for testing and remote GPU deployment, powered by [Speaches](https://github.com/speaches-ai/speaches) (`faster-whisper` + built-in Silero VAD) behind an OpenAI-compatible `/v1/audio/transcriptions` API.

## Quick Start (Local CPU Testing + Local Logos)

```bash
cp -n .env.example .env

# Start attached to the local logos-core Docker network:
make up-logos

# Download the configured Whisper model and run the end-to-end smoke test:
make test-smoke

# Or test with an actual recording file (.mp4, .wav, .mp3, .ogg):
./scripts/smoke-test.sh /path/to/recording.mp4
```

When started with `make up-logos`:
- From the **host**: `http://127.0.0.1:8099/v1`
- From inside **`logos-core-dev`** (same Docker network): `http://logos-transcriber:8000/v1`

## Deploying on a Separate GPU Server

On a server with an NVIDIA GPU and the NVIDIA Container Toolkit:

```bash
cp .env.example .env
# Edit .env:
#   TRANSCRIBER_BIND=0.0.0.0 (or put behind Nginx/Caddy with TLS)
#   API_KEY=<strong-random-token>
#   WHISPER_MODEL=deepdml/faster-whisper-large-v3-turbo-ct2

make up-gpu
make download-model
```

## Example API Call

```bash
curl -X POST http://127.0.0.1:8099/v1/audio/transcriptions \
  -H "Authorization: Bearer dev-transcriber-key" \
  -F "file=@recording.mp4" \
  -F "model=Systran/faster-whisper-small" \
  -F "response_format=verbose_json" \
  -F "vad_filter=true"
```

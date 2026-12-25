#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${ROOT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env"
  set +a
fi

BASE_URL="${TRANSCRIBER_URL:-http://127.0.0.1:${TRANSCRIBER_PORT:-8099}}"
API_KEY="${API_KEY:-dev-transcriber-key}"
MODEL="${WHISPER_MODEL:-Systran/faster-whisper-small}"
AUDIO_FILE="${1:-}"
TMP_WAV=""

cleanup() {
  if [[ -n "${TMP_WAV}" && -f "${TMP_WAV}" ]]; then
    rm -f "${TMP_WAV}"
  fi
}
trap cleanup EXIT

echo "1. Checking /health at ${BASE_URL}..."
curl -fsS "${BASE_URL}/health"
echo ""

echo "2. Checking /v1/models..."
curl -fsS -H "Authorization: Bearer ${API_KEY}" "${BASE_URL}/v1/models" >/dev/null
echo "   OK"

echo "3. Ensuring model '${MODEL}' is installed..."
curl -fsS -X POST \
  -H "Authorization: Bearer ${API_KEY}" \
  "${BASE_URL}/v1/models/${MODEL}" >/dev/null
echo "   Model ready."

if [[ -z "${AUDIO_FILE}" ]]; then
  TMP_WAV="$(mktemp /tmp/logos-transcriber-test-XXXXXX.wav)"
  echo "4. No audio file passed; generating 2s 16kHz mono test WAV (${TMP_WAV})..."
  python3 - "${TMP_WAV}" <<'PY'
import math, struct, sys, wave
path = sys.argv[1]
rate = 16000
secs = 2
with wave.open(path, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    # 1s silence + 1s quiet 440Hz tone (verifies end-to-end decoding + VAD/ASR path)
    frames = bytearray()
    for i in range(rate * secs):
        val = 0 if i < rate else int(1200 * math.sin(2 * math.pi * 440 * i / rate))
        frames += struct.pack("<h", val)
    w.writeframes(frames)
PY
  AUDIO_FILE="${TMP_WAV}"
else
  echo "4. Using provided audio file: ${AUDIO_FILE}"
fi

echo "5. Calling POST ${BASE_URL}/v1/audio/transcriptions (model=${MODEL}, verbose_json, vad_filter=true)..."
curl -fsS -X POST "${BASE_URL}/v1/audio/transcriptions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "file=@${AUDIO_FILE}" \
  -F "model=${MODEL}" \
  -F "response_format=verbose_json" \
  -F "vad_filter=true" \
  | python3 -m json.tool

echo "Smoke test passed."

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

DEFAULT_HOST="${TRANSCRIBER_BIND:-127.0.0.1}"
if [[ "${DEFAULT_HOST}" == "0.0.0.0" || "${DEFAULT_HOST}" == "::" ]]; then
  DEFAULT_HOST="127.0.0.1"
fi
BASE_URL="${TRANSCRIBER_URL:-http://${DEFAULT_HOST}:${TRANSCRIBER_PORT:-8099}}"
API_KEY="${API_KEY:-dev-transcriber-key}"
MODEL="${ASR_MODEL:-nvidia/parakeet-tdt-0.6b-v3}"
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

echo "2. Verifying Bearer auth enforcement (expect HTTP 401 without/wrong token)..."
UNAUTH_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${BASE_URL}/v1/models")"
BAD_CODE="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer wrong-token" "${BASE_URL}/v1/models")"
echo "   No token -> HTTP ${UNAUTH_CODE}, wrong token -> HTTP ${BAD_CODE}"
if [[ "${UNAUTH_CODE}" != "401" || "${BAD_CODE}" != "401" ]]; then
  echo "   ERROR: Expected HTTP 401 for unauthenticated requests" >&2
  exit 1
fi

echo "3. Ensuring model '${MODEL}' is installed..."
if curl -fsS -o /dev/null -H "Authorization: Bearer ${API_KEY}" "${BASE_URL}/v1/models/${MODEL}" 2>/dev/null; then
  echo "   Model already installed locally."
else
  curl -fsS -X POST \
    -H "Authorization: Bearer ${API_KEY}" \
    "${BASE_URL}/v1/models/${MODEL}" >/dev/null
  echo "   Model downloaded and ready."
fi

if [[ -z "${AUDIO_FILE}" ]]; then
  TMP_WAV="$(mktemp /tmp/logos-transcriber-test-XXXXXX.wav)"
  echo "4. No audio file passed; generating 2s 16kHz mono non-speech tone WAV (${TMP_WAV})..."
  python3 - "${TMP_WAV}" <<'PY'
import math, struct, sys, wave
path = sys.argv[1]
rate = 16000
secs = 2
with wave.open(path, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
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

echo "5. Testing POST ${BASE_URL}/v1/audio/transcriptions (model=${MODEL}, verbose_json, vad_filter=true)..."
curl -fsS -X POST "${BASE_URL}/v1/audio/transcriptions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "file=@${AUDIO_FILE}" \
  -F "model=${MODEL}" \
  -F "response_format=verbose_json" \
  -F "vad_filter=true" \
  | python3 -m json.tool

echo "6. Verifying GET ${BASE_URL}/v1/models lists '${MODEL}'..."
curl -fsS -H "Authorization: Bearer ${API_KEY}" "${BASE_URL}/v1/models" | python3 -m json.tool

echo "All smoke tests passed."

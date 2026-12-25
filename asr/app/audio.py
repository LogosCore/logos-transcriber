"""Audio decoding and stereo downmixing to 16 kHz mono float32."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

TARGET_SAMPLE_RATE = 16_000


class AudioDecodeError(ValueError):
    """Raised when an uploaded media file cannot be decoded into audio."""


def smart_downmix_mono_int16(stereo_i16: npt.NDArray[np.int16]) -> npt.NDArray[np.float32]:
    """Convert shape (N, 2) int16 stereo PCM to shape (N,) float32 in [-1, 1].

    Preserves unity gain when one stereo line-in channel is unconnected/silent
    and avoids destructive cancellation on phase-inverted dual-microphone inputs.
    """
    if stereo_i16.size == 0:
        return np.zeros(0, dtype=np.float32)

    left = stereo_i16[:, 0].astype(np.float32)
    right = stereo_i16[:, 1].astype(np.float32)

    e_l = float(np.dot(left, left))
    e_r = float(np.dot(right, right))

    if e_l > 0.0 and e_r < e_l * 0.01:
        mono = left
    elif e_r > 0.0 and e_l < e_r * 0.01:
        mono = right
    elif e_l > 0.0 and e_r > 0.0 and float(np.dot(left, right)) < -0.5 * float(np.sqrt(e_l * e_r)):
        mono = right if e_r > e_l else left
    else:
        mono = (left + right) * 0.5

    return mono / 32768.0


def _try_fast_wav_16k(file_path: Path) -> tuple[npt.NDArray[np.float32], float] | None:
    """Zero-subprocess fast path for 16 kHz 16-bit PCM WAV files (live chunks)."""
    try:
        with file_path.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return None

        with wave.open(str(file_path), "rb") as wf:
            if wf.getcomptype() != "NONE" or wf.getsampwidth() != 2 or wf.getframerate() != TARGET_SAMPLE_RATE:
                return None
            channels = wf.getnchannels()
            if channels not in (1, 2):
                return None
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (OSError, wave.Error, EOFError):
        return None

    samples = np.frombuffer(raw, dtype="<i2")
    if channels == 1:
        waveform = samples.astype(np.float32) / 32768.0
    else:
        usable = (samples.size // 2) * 2
        waveform = smart_downmix_mono_int16(samples[:usable].reshape(-1, 2))

    duration_s = float(waveform.size) / float(TARGET_SAMPLE_RATE)
    return waveform, duration_s


def decode_audio_to_16k_mono(file_path: Path) -> tuple[npt.NDArray[np.float32], float]:
    """Decode any audio/video file (.wav, .mp4, .mkv, .ogg, .mp3, .webm) to 16 kHz mono float32."""
    fast = _try_fast_wav_16k(file_path)
    if fast is not None:
        return fast

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(file_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip() or "ffmpeg exited with non-zero status"
        raise AudioDecodeError(f"Could not decode audio: {err_msg}")

    raw = proc.stdout
    if not raw:
        return np.zeros(0, dtype=np.float32), 0.0

    samples = np.frombuffer(raw, dtype="<i2")
    usable = (samples.size // 2) * 2
    if usable == 0:
        return np.zeros(0, dtype=np.float32), 0.0

    waveform = smart_downmix_mono_int16(samples[:usable].reshape(-1, 2))
    duration_s = float(waveform.size) / float(TARGET_SAMPLE_RATE)
    return waveform, duration_s

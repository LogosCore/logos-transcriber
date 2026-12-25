"""Runtime configuration for Logos Transcriber."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ASR_MODEL = "nvidia/parakeet-tdt-0.6b-v3"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=False)

    asr_model: str = DEFAULT_ASR_MODEL
    asr_device: Literal["cpu", "cuda", "auto"] = "cpu"
    asr_quantization: str = "auto"
    asr_cpu_threads: int = 8
    asr_model_ttl: int = 600
    asr_max_concurrency: int = 2
    asr_batch_size: int = 4
    asr_preload: bool = False
    asr_auto_download: bool = True

    whisper_compute_type: str = "auto"

    asr_min_avg_logprob: float = -0.72

    vad_threshold: float = 0.55
    vad_min_speech_ms: float = 300.0
    vad_min_silence_ms: float = 600.0
    vad_speech_pad_ms: float = 200.0
    vad_max_speech_s: float = 22.0

    log_level: str = "info"


settings = Settings()

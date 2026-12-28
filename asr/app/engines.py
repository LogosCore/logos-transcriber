"""Multi-engine ASR manager: ONNX Runtime (Parakeet TDT v3 / Canary + Silero VAD), TinyASR (INT4), and Faster-Whisper."""

from __future__ import annotations

import gc
import logging
import math
import os
import re
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from faster_whisper import WhisperModel
from faster_whisper import utils as fw_utils
import onnx_asr
from onnx_asr.model_specs import create_asr_resolver, create_vad_resolver
from onnx_asr.utils import LanguageNotSupportedError

from app.config import Settings
from app.langid import detect_language_code
from app.tinyasr_engine import (
    TINYASR_HF_REPO,
    TinyAsrRunner,
    TinyLidRunner,
    download_and_gunzip_hf_file,
    group_words_into_segments,
)

logger = logging.getLogger("logos_transcriber.engines")

PARAKEET_V3_LANGUAGES = [
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr",
    "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro",
    "ru", "sk", "sl", "sv", "uk",
]


@dataclass(frozen=True)
class ModelEntry:
    canonical_id: str
    engine: Literal["onnx", "whisper", "tinyasr"]
    owned_by: str
    languages: list[str]
    onnx_model: str = ""
    repo_id: str | None = None
    subfolder: str | None = None
    fixed_quantization: str | None = None
    takes_language: bool = False
    tinyasr_pack: str = ""
    description: str = ""


@dataclass
class SegmentOut:
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0


@dataclass
class TranscriptionOut:
    language: str
    duration: float
    text: str
    segments: list[SegmentOut] = field(default_factory=list)


# Built-in curated registry & aliases.
_CURATED_MODELS: tuple[ModelEntry, ...] = (
    ModelEntry(
        canonical_id="nvidia/parakeet-tdt-0.6b-v3",
        engine="onnx",
        owned_by="nvidia",
        languages=PARAKEET_V3_LANGUAGES,
        onnx_model="nemo-parakeet-tdt-0.6b-v3",
        repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
        takes_language=False,
        description="NVIDIA Parakeet TDT 0.6B v3 (25 European languages incl. uk/ru/en, fast transducer, zero Whisper hallucinations)",
    ),
    ModelEntry(
        canonical_id="oruk/orukeet",
        engine="onnx",
        owned_by="oruk",
        languages=PARAKEET_V3_LANGUAGES,
        onnx_model="nemo-conformer-tdt",
        repo_id="oruk/orukeet",
        subfolder="onnx/combined-v0.1.0-int8",
        fixed_quantization="int8",
        takes_language=False,
        description="Community fine-tune of Parakeet TDT 0.6B v3 across 25 European languages (INT8 ONNX)",
    ),
    ModelEntry(
        canonical_id="nvidia/canary-1b-v2",
        engine="onnx",
        owned_by="nvidia",
        languages=PARAKEET_V3_LANGUAGES,
        onnx_model="nemo-canary-1b-v2",
        repo_id="istupakov/canary-1b-v2-onnx",
        takes_language=True,
        description="NVIDIA Canary 1B v2 (25 European languages, requires explicit language code)",
    ),
    ModelEntry(
        canonical_id="nvidia/parakeet-tdt-0.6b-v2",
        engine="onnx",
        owned_by="nvidia",
        languages=["en"],
        onnx_model="nemo-parakeet-tdt-0.6b-v2",
        repo_id="istupakov/parakeet-tdt-0.6b-v2-onnx",
        takes_language=False,
        description="NVIDIA Parakeet TDT 0.6B v2 (English-only)",
    ),
    ModelEntry(
        canonical_id="Systran/faster-whisper-large-v2",
        engine="whisper",
        owned_by="Systran",
        languages=["multilingual"],
        description="Faster-Whisper Large v2 (CTranslate2, condition_on_previous_text=False)",
    ),
    ModelEntry(
        canonical_id="deepdml/faster-whisper-large-v3-turbo-ct2",
        engine="whisper",
        owned_by="deepdml",
        languages=["multilingual"],
        description="Faster-Whisper Large v3 Turbo (CTranslate2)",
    ),
    ModelEntry(
        canonical_id="Systran/faster-whisper-small",
        engine="whisper",
        owned_by="Systran",
        languages=["multilingual"],
        description="Faster-Whisper Small (CTranslate2 lightweight baseline)",
    ),
    ModelEntry(
        canonical_id="TelegramMessenger/TinyASR/en-ru-uk",
        engine="tinyasr",
        owned_by="TelegramMessenger",
        languages=["en", "ru", "uk"],
        repo_id=TINYASR_HF_REPO,
        tinyasr_pack="en-ru-uk",
        description="Telegram TinyASR INT4 (31 MiB pack, ~46 MB RAM, en/ru/uk + tinylid + Silero VAD, GPL-3.0)",
    ),
    ModelEntry(
        canonical_id="TelegramMessenger/TinyASR/en-es-it-pt",
        engine="tinyasr",
        owned_by="TelegramMessenger",
        languages=["en", "es", "it", "pt"],
        repo_id=TINYASR_HF_REPO,
        tinyasr_pack="en-es-it-pt",
        description="Telegram TinyASR INT4 (30 MiB pack, en/es/it/pt + tinylid + Silero VAD, GPL-3.0)",
    ),
    ModelEntry(
        canonical_id="TelegramMessenger/TinyASR/fr-de",
        engine="tinyasr",
        owned_by="TelegramMessenger",
        languages=["fr", "de"],
        repo_id=TINYASR_HF_REPO,
        tinyasr_pack="fr-de",
        description="Telegram TinyASR INT4 (30 MiB pack, fr/de + tinylid + Silero VAD, GPL-3.0)",
    ),
    ModelEntry(
        canonical_id="TelegramMessenger/TinyASR/pl-cs-sk",
        engine="tinyasr",
        owned_by="TelegramMessenger",
        languages=["pl", "cs", "sk"],
        repo_id=TINYASR_HF_REPO,
        tinyasr_pack="pl-cs-sk",
        description="Telegram TinyASR INT4 (30 MiB pack, pl/cs/sk + tinylid + Silero VAD, GPL-3.0)",
    ),
)

_ALIASES: dict[str, str] = {
    "nvidia/parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
    "parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
    "nemo-parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
    "istupakov/parakeet-tdt-0.6b-v3-onnx": "nvidia/parakeet-tdt-0.6b-v3",
    "parakeet": "nvidia/parakeet-tdt-0.6b-v3",
    "oruk/orukeet": "oruk/orukeet",
    "orukeet": "oruk/orukeet",
    "nvidia/canary-1b-v2": "nvidia/canary-1b-v2",
    "canary-1b-v2": "nvidia/canary-1b-v2",
    "nemo-canary-1b-v2": "nvidia/canary-1b-v2",
    "nemo-canary-1b-v2-timestamps": "nvidia/canary-1b-v2",
    "istupakov/canary-1b-v2-onnx": "nvidia/canary-1b-v2",
    "nvidia/parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
    "nemo-parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
    "istupakov/parakeet-tdt-0.6b-v2-onnx": "nvidia/parakeet-tdt-0.6b-v2",
    "telegrammessenger/tinyasr": "TelegramMessenger/TinyASR/en-ru-uk",
    "tinyasr": "TelegramMessenger/TinyASR/en-ru-uk",
    "tinyasr/en-ru-uk": "TelegramMessenger/TinyASR/en-ru-uk",
    "tinyasr/en-es-it-pt": "TelegramMessenger/TinyASR/en-es-it-pt",
    "tinyasr/fr-de": "TelegramMessenger/TinyASR/fr-de",
    "tinyasr/pl-cs-sk": "TelegramMessenger/TinyASR/pl-cs-sk",
}

_CURATED_BY_ID: dict[str, ModelEntry] = {m.canonical_id: m for m in _CURATED_MODELS}

_BUILTIN_ONNX_NAMES = {
    "gigaam-v2-ctc",
    "gigaam-v2-rnnt",
    "gigaam-v3-ctc",
    "gigaam-v3-rnnt",
    "gigaam-v3-e2e-ctc",
    "gigaam-v3-e2e-rnnt",
    "gigaam-multilingual-ctc",
    "gigaam-multilingual-large-ctc",
    "nemo-fastconformer-ru-ctc",
    "nemo-fastconformer-ru-rnnt",
    "nemo-parakeet-ctc-0.6b",
    "nemo-parakeet-rnnt-0.6b",
    "whisper-base",
}


_TINYASR_PACK_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def resolve_entry(model_id: str) -> ModelEntry:
    raw = model_id.strip()
    canonical = _ALIASES.get(raw, _ALIASES.get(raw.lower(), raw))
    if canonical in _CURATED_BY_ID:
        return _CURATED_BY_ID[canonical]

    # Dynamic TelegramMessenger/TinyASR/<pack> or tinyasr/<pack> (any of the 38 HF packs).
    lower = canonical.lower()
    pack = ""
    if lower.startswith("telegrammessenger/tinyasr/"):
        pack = canonical.split("/", 2)[2].strip()
    elif lower.startswith("tinyasr/"):
        pack = canonical.split("/", 1)[1].strip()
    if pack:
        pack = pack.removesuffix(".tzf.gz").removesuffix(".tzf")
        if not _TINYASR_PACK_RE.match(pack):
            raise ValueError(f"Invalid TinyASR pack name: '{pack}'")
        cid = f"TelegramMessenger/TinyASR/{pack}"
        if cid in _CURATED_BY_ID:
            return _CURATED_BY_ID[cid]
        return ModelEntry(
            canonical_id=cid,
            engine="tinyasr",
            owned_by="TelegramMessenger",
            languages=pack.split("-"),
            repo_id=TINYASR_HF_REPO,
            tinyasr_pack=pack,
            description=f"Telegram TinyASR INT4 pack '{pack}' (GPL-3.0)",
        )
    if canonical in _BUILTIN_ONNX_NAMES:
        return ModelEntry(
            canonical_id=canonical,
            engine="onnx",
            owned_by="onnx-asr",
            languages=["multilingual"],
            onnx_model=canonical,
        )
    if canonical.endswith("-onnx") and "/" in canonical:
        owner = canonical.split("/", 1)[0]
        return ModelEntry(
            canonical_id=canonical,
            engine="onnx",
            owned_by=owner,
            languages=["multilingual"],
            onnx_model=canonical,
            repo_id=canonical,
        )
    owner = canonical.split("/", 1)[0] if "/" in canonical else "community"
    return ModelEntry(
        canonical_id=canonical,
        engine="whisper",
        owned_by=owner,
        languages=["multilingual"],
    )


def _compression_ratio(text: str) -> float:
    encoded = text.encode("utf-8")
    if not encoded:
        return 1.0
    compressed = zlib.compress(encoded)
    return round(float(len(encoded)) / float(max(1, len(compressed))), 3)


@dataclass
class _LoadedModel:
    entry: ModelEntry
    runner: Any
    last_used: float


class EngineManager:
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self._preload_cuda_dlls_if_needed()
        self.device = self._select_device(cfg.asr_device)
        self.providers = self._select_ort_providers(self.device)
        self.semaphore = threading.Semaphore(max(1, cfg.asr_max_concurrency))

        self._lock = threading.RLock()
        self._download_locks: dict[str, threading.Lock] = {}
        self._loaded: dict[str, _LoadedModel] = {}
        self._vad: Any | None = None
        self._tinylid: TinyLidRunner | None = None

        logger.info(
            "Initialized EngineManager: default_model=%s device=%s ort_providers=%s available_ort=%s quantization=%s ttl=%ss",
            cfg.asr_model,
            self.device,
            self.providers,
            ort.get_available_providers(),
            cfg.asr_quantization,
            cfg.asr_model_ttl,
        )

        if cfg.asr_model_ttl > 0:
            t = threading.Thread(target=self._eviction_loop, daemon=True, name="asr-ttl-evictor")
            t.start()

    def _preload_cuda_dlls_if_needed(self) -> None:
        if self.cfg.asr_device in ("cuda", "auto") and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(directory="")
            except Exception as exc:  # noqa: BLE001
                logger.debug("onnxruntime.preload_dlls skipped: %s", exc)

    @staticmethod
    def _select_device(requested: str) -> Literal["cpu", "cuda"]:
        avail = ort.get_available_providers()
        if requested == "cuda":
            if "CUDAExecutionProvider" in avail:
                return "cuda"
            logger.warning(
                "ASR_DEVICE=cuda requested, but CUDAExecutionProvider is not in %s; falling back to CPU!",
                avail,
            )
            return "cpu"
        if requested == "auto":
            return "cuda" if "CUDAExecutionProvider" in avail else "cpu"
        return "cpu"

    @staticmethod
    def _select_ort_providers(device: Literal["cpu", "cuda"]) -> list[str]:
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _ort_sess_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self.cfg.asr_cpu_threads)
        opts.inter_op_num_threads = 1
        return opts

    def _effective_onnx_quantization(self, entry: ModelEntry) -> str | None:
        if entry.fixed_quantization is not None:
            return entry.fixed_quantization
        q = self.cfg.asr_quantization.strip().lower()
        if q in ("none", "fp32", "float32", ""):
            return None
        if q == "auto":
            # Keep FP32 on CUDA: Parakeet TDT's FP16 export does not block Layer 0's
            # scaled projection and overflows FP16 (>65504 -> NaN) on CUDA TensorCores,
            # whereas FP32 uses ~2.5 GB VRAM with full dynamic range.
            return None if self.device == "cuda" else "int8"
        return q

    @staticmethod
    def _onnx_cache_root() -> Path:
        hub_cache = Path(os.environ.get("HF_HUB_CACHE", "/home/transcriber/.cache/huggingface/hub"))
        return hub_cache / "onnx-local"

    def _onnx_model_dir(self, entry: ModelEntry, quant: str | None) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "--", entry.canonical_id).strip("-")
        q_tag = quant or "fp32"
        return self._onnx_cache_root() / f"{slug}--{q_tag}"

    def _onnx_vad_dir(self) -> Path:
        return self._onnx_cache_root() / "silero-vad"

    @staticmethod
    def _tinyasr_cache_root() -> Path:
        hub_cache = Path(os.environ.get("HF_HUB_CACHE", "/home/transcriber/.cache/huggingface/hub"))
        return hub_cache / "tinyasr-local"

    def _tinyasr_pack_path(self, pack: str) -> Path:
        return self._tinyasr_cache_root() / f"{pack}.tzf"

    def _tinyasr_vad_path(self) -> Path:
        return self._tinyasr_cache_root() / "silero_vad.onnx"

    def _tinyasr_lid_path(self) -> Path:
        return self._tinyasr_cache_root() / "tinylid.bin"

    def _effective_whisper_compute_type(self) -> str:
        ct = self.cfg.whisper_compute_type.strip().lower()
        if ct and ct != "auto":
            return ct
        return "int8_float16" if self.device == "cuda" else "int8"

    def _download_lock_for(self, canonical_id: str) -> threading.Lock:
        with self._lock:
            lock = self._download_locks.get(canonical_id)
            if lock is None:
                lock = threading.Lock()
                self._download_locks[canonical_id] = lock
            return lock

    # ------------------------------------------------------------------
    # Registry & Model Download / Cache Inspection
    # ------------------------------------------------------------------

    def list_registry_models(self) -> list[dict[str, Any]]:
        now = int(time.time())
        return [
            {
                "id": m.canonical_id,
                "object": "model",
                "created": now,
                "owned_by": m.owned_by,
                "engine": m.engine,
                "language": m.languages,
                "description": m.description,
            }
            for m in _CURATED_MODELS
        ]

    def is_model_installed(self, model_id: str) -> tuple[bool, ModelEntry, int]:
        entry = resolve_entry(model_id)
        if entry.engine == "onnx":
            vad_dir = self._onnx_vad_dir()
            if not vad_dir.is_dir():
                return False, entry, 0
            quant = self._effective_onnx_quantization(entry)
            candidates = [quant, None] if quant is not None and entry.fixed_quantization is None else [quant]
            for candidate_q in candidates:
                model_dir = self._onnx_model_dir(entry, candidate_q)
                if not model_dir.is_dir():
                    continue
                try:
                    resolver = create_asr_resolver(
                        entry.onnx_model,
                        local_dir=model_dir,
                        repo_id=entry.repo_id,
                        subfolder=entry.subfolder,
                        offline=True,
                    )
                    files = resolver.resolve_model(quantization=candidate_q)
                    vad_files = create_vad_resolver("silero-vad", local_dir=vad_dir, offline=True).resolve_model()
                    mtimes = [int(p.stat().st_mtime) for p in (*files.values(), *vad_files.values()) if p.exists()]
                    return True, entry, (max(mtimes) if mtimes else int(time.time()))
                except Exception:  # noqa: BLE001
                    continue
            return False, entry, 0

        if entry.engine == "tinyasr":
            pack_path = self._tinyasr_pack_path(entry.tinyasr_pack)
            vad_path = self._tinyasr_vad_path()
            lid_path = self._tinyasr_lid_path()
            if pack_path.is_file() and vad_path.is_file() and lid_path.is_file():
                mtimes = [int(p.stat().st_mtime) for p in (pack_path, vad_path, lid_path)]
                return True, entry, max(mtimes)
            return False, entry, 0

        # faster-whisper model check in local HF cache
        try:
            local_dir = Path(fw_utils.download_model(entry.canonical_id, local_files_only=True))
            mtime = int(local_dir.stat().st_mtime) if local_dir.exists() else int(time.time())
            return True, entry, mtime
        except Exception:  # noqa: BLE001
            return False, entry, 0

    def list_installed_models(self) -> list[dict[str, Any]]:
        candidates = {m.canonical_id for m in _CURATED_MODELS}
        candidates.add(resolve_entry(self.cfg.asr_model).canonical_id)
        with self._lock:
            candidates.update(self._loaded.keys())

        installed: list[dict[str, Any]] = []
        for cid in sorted(candidates):
            ok, entry, created = self.is_model_installed(cid)
            if ok:
                installed.append(
                    {
                        "id": entry.canonical_id,
                        "object": "model",
                        "created": created,
                        "owned_by": entry.owned_by,
                        "engine": entry.engine,
                        "language": entry.languages,
                    }
                )
        return installed

    def download_model(self, model_id: str) -> dict[str, Any]:
        entry = resolve_entry(model_id)
        dlock = self._download_lock_for(entry.canonical_id)
        with dlock:
            t0 = time.monotonic()
            if entry.engine == "onnx":
                quant = self._effective_onnx_quantization(entry)
                vad_dir = self._onnx_vad_dir()
                model_dir = self._onnx_model_dir(entry, quant)
                logger.info(
                    "Downloading ONNX ASR model '%s' (onnx=%s, repo=%s, quantization=%s, dir=%s) + silero-vad...",
                    entry.canonical_id,
                    entry.onnx_model,
                    entry.repo_id,
                    quant or "fp32",
                    model_dir,
                )
                create_vad_resolver("silero-vad", local_dir=vad_dir, offline=False).resolve_model()
                resolver = create_asr_resolver(
                    entry.onnx_model,
                    local_dir=model_dir,
                    repo_id=entry.repo_id,
                    subfolder=entry.subfolder,
                    offline=False,
                )
                try:
                    files = resolver.resolve_model(quantization=quant)
                except FileNotFoundError:
                    if quant is not None and entry.fixed_quantization is None:
                        fallback_dir = self._onnx_model_dir(entry, None)
                        logger.warning(
                            "Quantization '%s' not available in '%s'; downloading default FP32 weights into %s.",
                            quant,
                            entry.canonical_id,
                            fallback_dir,
                        )
                        fb_resolver = create_asr_resolver(
                            entry.onnx_model,
                            local_dir=fallback_dir,
                            repo_id=entry.repo_id,
                            subfolder=entry.subfolder,
                            offline=False,
                        )
                        files = fb_resolver.resolve_model(quantization=None)
                    else:
                        raise
                mtimes = [int(p.stat().st_mtime) for p in files.values() if p.exists()]
                created = max(mtimes) if mtimes else int(time.time())
            elif entry.engine == "tinyasr":
                pack = entry.tinyasr_pack
                pack_path = self._tinyasr_pack_path(pack)
                vad_path = self._tinyasr_vad_path()
                lid_path = self._tinyasr_lid_path()
                logger.info(
                    "Downloading TinyASR pack '%s' (%s) + tinylid + silero_vad into %s...",
                    pack,
                    TINYASR_HF_REPO,
                    self._tinyasr_cache_root(),
                )
                download_and_gunzip_hf_file("models/silero_vad.onnx.gz", vad_path)
                download_and_gunzip_hf_file("models/tinylid.bin.gz", lid_path)
                download_and_gunzip_hf_file(f"models/{pack}.tzf.gz", pack_path)
                mtimes = [int(p.stat().st_mtime) for p in (pack_path, vad_path, lid_path)]
                created = max(mtimes)
            else:
                logger.info("Downloading Faster-Whisper model '%s'...", entry.canonical_id)
                local_dir = Path(fw_utils.download_model(entry.canonical_id, local_files_only=False))
                created = int(local_dir.stat().st_mtime) if local_dir.exists() else int(time.time())

            logger.info("Model '%s' ready in %.2fs.", entry.canonical_id, time.monotonic() - t0)
            return {
                "id": entry.canonical_id,
                "object": "model",
                "created": created,
                "owned_by": entry.owned_by,
                "engine": entry.engine,
                "language": entry.languages,
            }

    # ------------------------------------------------------------------
    # Loading & Inference
    # ------------------------------------------------------------------

    def _get_or_load_vad(self) -> Any:
        with self._lock:
            if self._vad is None:
                vad_dir = self._onnx_vad_dir()
                if not vad_dir.is_dir():
                    create_vad_resolver("silero-vad", local_dir=vad_dir, offline=False).resolve_model()
                # Silero VAD is tiny (~2 MB) and fast on CPU, avoiding tiny GPU kernel launch overhead per 32ms frame.
                self._vad = onnx_asr.load_vad(
                    "silero-vad",
                    path=vad_dir,
                    sess_options=self._ort_sess_options(),
                    providers=["CPUExecutionProvider"],
                )
            return self._vad

    def _get_or_load_tinylid(self) -> TinyLidRunner:
        with self._lock:
            if self._tinylid is None:
                vad_path = self._tinyasr_vad_path()
                lid_path = self._tinyasr_lid_path()
                if not vad_path.is_file():
                    download_and_gunzip_hf_file("models/silero_vad.onnx.gz", vad_path)
                if not lid_path.is_file():
                    download_and_gunzip_hf_file("models/tinylid.bin.gz", lid_path)
                self._tinylid = TinyLidRunner(lid_path, vad_path, threads=self.cfg.asr_cpu_threads)
            return self._tinylid

    def _get_or_load(self, entry: ModelEntry) -> _LoadedModel:
        with self._lock:
            existing = self._loaded.get(entry.canonical_id)
            if existing is not None:
                existing.last_used = time.monotonic()
                return existing

        installed, _, _ = self.is_model_installed(entry.canonical_id)
        if not installed:
            if not self.cfg.asr_auto_download:
                raise FileNotFoundError(
                    f"Model '{entry.canonical_id}' is not installed locally. Download it via POST /v1/models/{entry.canonical_id}"
                )
            self.download_model(entry.canonical_id)

        with self._lock:
            existing = self._loaded.get(entry.canonical_id)
            if existing is not None:
                existing.last_used = time.monotonic()
                return existing

            t0 = time.monotonic()
            if entry.engine == "onnx":
                quant = self._effective_onnx_quantization(entry)
                sess_opts = self._ort_sess_options()
                model_dir = self._onnx_model_dir(entry, quant)
                if not model_dir.is_dir() and quant is not None and entry.fixed_quantization is None:
                    fb_dir = self._onnx_model_dir(entry, None)
                    if fb_dir.is_dir():
                        model_dir = fb_dir
                        quant = None
                runner = onnx_asr.load_model(
                    entry.onnx_model,
                    path=model_dir,
                    repo_id=entry.repo_id,
                    subfolder=entry.subfolder,
                    quantization=quant,
                    sess_options=sess_opts,
                    providers=self.providers,
                    preprocessor_config={"use_numpy_preprocessors": True},
                )
            elif entry.engine == "tinyasr":
                pack_path = self._tinyasr_pack_path(entry.tinyasr_pack)
                vad_path = self._tinyasr_vad_path()
                runner = TinyAsrRunner(pack_path, vad_path, threads=self.cfg.asr_cpu_threads)
            else:
                compute_type = self._effective_whisper_compute_type()
                runner = WhisperModel(
                    entry.canonical_id,
                    device=self.device,
                    compute_type=compute_type,
                    cpu_threads=max(1, self.cfg.asr_cpu_threads),
                )

            loaded = _LoadedModel(entry=entry, runner=runner, last_used=time.monotonic())
            self._loaded[entry.canonical_id] = loaded
            logger.info(
                "Loaded model '%s' (engine=%s, device=%s) in %.2fs.",
                entry.canonical_id,
                entry.engine,
                self.device,
                time.monotonic() - t0,
            )
            return loaded

    def preload_default(self) -> None:
        entry = resolve_entry(self.cfg.asr_model)
        installed, _, _ = self.is_model_installed(entry.canonical_id)
        if installed or self.cfg.asr_preload:
            try:
                self._get_or_load(entry)
                if entry.engine == "onnx":
                    self._get_or_load_vad()
                elif entry.engine == "tinyasr":
                    self._get_or_load_tinylid()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Preload of '%s' skipped: %s", entry.canonical_id, exc)

    def _eviction_loop(self) -> None:
        while True:
            time.sleep(30)
            ttl = self.cfg.asr_model_ttl
            if ttl <= 0:
                continue
            now = time.monotonic()
            evicted: list[str] = []
            with self._lock:
                for cid, lm in list(self._loaded.items()):
                    if now - lm.last_used > ttl:
                        del self._loaded[cid]
                        evicted.append(cid)
            if evicted:
                gc.collect()
                logger.info("Unloaded idle ASR models after %ds TTL: %s", ttl, evicted)

    def transcribe(
        self,
        waveform: npt.NDArray[np.float32],
        duration_s: float,
        *,
        model_id: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
        temperature: float = 0.0,
        vad_filter: bool = True,
    ) -> TranscriptionOut:
        entry = resolve_entry(model_id or self.cfg.asr_model)
        if waveform.size < 1600:  # < 100 ms
            return TranscriptionOut(language=language or "", duration=duration_s, text="", segments=[])

        loaded = self._get_or_load(entry)
        loaded.last_used = time.monotonic()

        with self.semaphore:
            loaded.last_used = time.monotonic()
            if entry.engine == "onnx":
                return self._transcribe_onnx(loaded, waveform, duration_s, language=language, vad_filter=vad_filter)
            if entry.engine == "tinyasr":
                return self._transcribe_tinyasr(
                    loaded,
                    waveform,
                    duration_s,
                    language=language,
                    prompt=prompt,
                )
            return self._transcribe_whisper(
                loaded,
                waveform,
                duration_s,
                language=language,
                prompt=prompt,
                temperature=temperature,
                vad_filter=vad_filter,
            )

    def _transcribe_onnx(
        self,
        loaded: _LoadedModel,
        waveform: npt.NDArray[np.float32],
        duration_s: float,
        *,
        language: str | None,
        vad_filter: bool,
    ) -> TranscriptionOut:
        asr = loaded.runner
        lang_kw: dict[str, Any] = {}
        clean_lang = (language or "").strip().lower()
        if loaded.entry.takes_language and clean_lang:
            lang_kw["language"] = clean_lang

        segments: list[SegmentOut] = []
        texts: list[str] = []
        detected_langs: list[str] = []

        try:
            if vad_filter or duration_s > 25.0:
                vad = self._get_or_load_vad()
                vad_asr = asr.with_vad(
                    vad,
                    threshold=self.cfg.vad_threshold,
                    min_speech_duration_ms=self.cfg.vad_min_speech_ms,
                    min_silence_duration_ms=self.cfg.vad_min_silence_ms,
                    speech_pad_ms=self.cfg.vad_speech_pad_ms,
                    max_speech_duration_s=self.cfg.vad_max_speech_s,
                ).with_timestamps()

                seg_iter = vad_asr.recognize(
                    waveform,
                    sample_rate=16_000,
                    batch_size=max(1, self.cfg.asr_batch_size),
                    **lang_kw,
                )
                out_idx = 0
                for seg in seg_iter:
                    text = (seg.text or "").strip()
                    if not text:
                        continue
                    avg_lp = float(np.mean(seg.logprobs)) if seg.logprobs else 0.0
                    if not math.isfinite(avg_lp):
                        logger.error(
                            "Non-finite token logprobs (%s) from '%s' on device=%s; skipping segment.",
                            avg_lp,
                            loaded.entry.canonical_id,
                            self.device,
                        )
                        continue
                    if seg.logprobs and avg_lp < self.cfg.asr_min_avg_logprob:
                        continue
                    out_idx += 1
                    start_s = float(seg.start)
                    end_s = float(seg.end)
                    # Tighten padded VAD boundaries using token timestamps when available.
                    if seg.timestamps:
                        tok_start = start_s + max(0.0, float(seg.timestamps[0]) - 0.06)
                        last_rel = float(seg.end_timestamps[-1]) if seg.end_timestamps else float(seg.timestamps[-1]) + 0.12
                        tok_end = start_s + last_rel + 0.06
                        start_s = max(start_s, min(end_s, tok_start))
                        end_s = min(end_s, max(start_s + 0.05, tok_end))

                    if getattr(seg, "language", None):
                        detected_langs.append(str(seg.language).lower())

                    segments.append(
                        SegmentOut(
                            id=out_idx,
                            start=round(start_s, 3),
                            end=round(end_s, 3),
                            text=text,
                            avg_logprob=round(avg_lp, 4),
                            no_speech_prob=0.0,
                            compression_ratio=_compression_ratio(text),
                        )
                    )
                    texts.append(text)
            else:
                res = asr.with_timestamps().recognize(waveform, sample_rate=16_000, **lang_kw)
                text = (res.text or "").strip()
                avg_lp = float(np.mean(res.logprobs)) if res.logprobs else 0.0
                if not math.isfinite(avg_lp):
                    logger.error(
                        "Non-finite token logprobs (%s) from '%s' on device=%s; dropping result.",
                        avg_lp,
                        loaded.entry.canonical_id,
                        self.device,
                    )
                elif text and (not res.logprobs or avg_lp >= self.cfg.asr_min_avg_logprob):
                    start_s = max(0.0, float(res.timestamps[0]) - 0.05) if res.timestamps else 0.0
                    end_s = (
                        min(duration_s, float(res.end_timestamps[-1]) + 0.05)
                        if res.end_timestamps
                        else duration_s
                    )
                    if getattr(res, "language", None):
                        detected_langs.append(str(res.language).lower())
                    segments.append(
                        SegmentOut(
                            id=1,
                            start=round(start_s, 3),
                            end=round(max(start_s, end_s), 3),
                            text=text,
                            avg_logprob=round(avg_lp, 4),
                            no_speech_prob=0.0,
                            compression_ratio=_compression_ratio(text),
                        )
                    )
                    texts.append(text)
        except LanguageNotSupportedError as exc:
            raise ValueError(f"Unsupported language '{clean_lang}' for model '{loaded.entry.canonical_id}'") from exc

        full_text = " ".join(texts).strip()
        out_lang = clean_lang
        if not out_lang:
            if detected_langs:
                out_lang = max(set(detected_langs), key=detected_langs.count)
            elif full_text:
                out_lang = detect_language_code(full_text)

        return TranscriptionOut(
            language=out_lang,
            duration=round(duration_s, 3),
            text=full_text,
            segments=segments,
        )

    def _transcribe_whisper(
        self,
        loaded: _LoadedModel,
        waveform: npt.NDArray[np.float32],
        duration_s: float,
        *,
        language: str | None,
        prompt: str | None,
        temperature: float,
        vad_filter: bool,
    ) -> TranscriptionOut:
        whisper: WhisperModel = loaded.runner
        clean_lang = (language or "").strip().lower() or None
        clean_prompt = (prompt or "").strip() or None

        seg_gen, info = whisper.transcribe(
            waveform,
            language=clean_lang,
            initial_prompt=clean_prompt,
            temperature=temperature,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )

        segments: list[SegmentOut] = []
        texts: list[str] = []
        for idx, s in enumerate(seg_gen, start=1):
            text = (s.text or "").strip()
            if not text:
                continue
            segments.append(
                SegmentOut(
                    id=idx,
                    start=round(float(s.start), 3),
                    end=round(float(s.end), 3),
                    text=text,
                    avg_logprob=round(float(s.avg_logprob), 4),
                    no_speech_prob=round(float(s.no_speech_prob), 4),
                    compression_ratio=round(float(s.compression_ratio), 3),
                )
            )
            texts.append(text)

        return TranscriptionOut(
            language=(info.language or clean_lang or ""),
            duration=round(float(info.duration or duration_s), 3),
            text=" ".join(texts).strip(),
            segments=segments,
        )

    def _transcribe_tinyasr(
        self,
        loaded: _LoadedModel,
        waveform: npt.NDArray[np.float32],
        duration_s: float,
        *,
        language: str | None,
        prompt: str | None,
    ) -> TranscriptionOut:
        runner: TinyAsrRunner = loaded.runner
        clean_lang = (language or "").strip()

        if clean_lang:
            resolved_lang = runner.resolve_language(clean_lang)
            if resolved_lang is None:
                raise ValueError(
                    f"Unsupported language '{clean_lang}' for TinyASR pack '{loaded.entry.tinyasr_pack}' "
                    f"(supports: {', '.join(runner.languages)})"
                )
            target_lang = resolved_lang
        elif len(runner.languages) == 1:
            target_lang = runner.languages[0]
        else:
            lid = self._get_or_load_tinylid()
            detected, _prob = lid.detect(waveform, runner.languages)
            if not detected:
                # tinylid's Silero VAD found no speech in the audio.
                return TranscriptionOut(language="", duration=round(duration_s, 3), text="", segments=[])
            target_lang = detected

        words = runner.transcribe(waveform, target_lang, prompt=prompt)
        grouped = group_words_into_segments(words)
        segments = [
            SegmentOut(
                id=idx,
                start=start_s,
                end=end_s,
                text=text,
                avg_logprob=0.0,
                no_speech_prob=0.0,
                compression_ratio=_compression_ratio(text),
            )
            for idx, (start_s, end_s, text) in enumerate(grouped, start=1)
        ]
        full_text = " ".join(s.text for s in segments).strip()
        return TranscriptionOut(
            language=target_lang.lower(),
            duration=round(duration_s, 3),
            text=full_text,
            segments=segments,
        )

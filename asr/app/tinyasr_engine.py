"""ctypes wrapper around libtinyasr.so (dkaraush/tinyasr + tinylid C API)."""

from __future__ import annotations

import ctypes as C
import gzip
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from huggingface_hub import hf_hub_download

logger = logging.getLogger("logos_transcriber.tinyasr")

TINYASR_HF_REPO = "TelegramMessenger/TinyASR"
_LIB_CANDIDATES = (
    os.environ.get("TINYASR_LIB_PATH", "").strip(),
    "/usr/local/lib/libtinyasr.so",
    "libtinyasr.so",
)

_SENTENCE_END = (".", "!", "?", "。", "？", "！", "…")
_PUNCT_NO_SPACE_BEFORE = (".", ",", "!", "?", ";", ":", ")", "]", "}", "»", "”", "。", "，", "？", "！", "、", "；", "：")


@dataclass(frozen=True)
class TinyAsrWord:
    text: str
    start: float
    end: float
    join: bool = False


class _TinyAsrLib:
    """Singleton handle to the loaded libtinyasr.so C API."""

    def __init__(self, path: str) -> None:
        lib = C.CDLL(path)
        self.path = path
        self.lib = lib

        # tinyasr.h
        lib.tinyasr_version.argtypes = []
        lib.tinyasr_version.restype = C.c_uint32

        lib.tinyasr_load_file.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]
        lib.tinyasr_load_file.restype = C.c_void_p

        lib.tinyasr_free.argtypes = [C.c_void_p]
        lib.tinyasr_free.restype = None

        lib.tinyasr_lang_count.argtypes = [C.c_void_p]
        lib.tinyasr_lang_count.restype = C.c_uint32

        lib.tinyasr_lang.argtypes = [C.c_void_p, C.c_uint32]
        lib.tinyasr_lang.restype = C.c_char_p

        lib.tinyasr_set_threads.argtypes = [C.c_void_p, C.c_uint32]
        lib.tinyasr_set_threads.restype = None

        lib.tinyasr_file_new.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p, C.c_size_t]
        lib.tinyasr_file_new.restype = C.c_void_p

        lib.tinyasr_file_set_context.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p, C.c_float]
        lib.tinyasr_file_set_context.restype = None

        lib.tinyasr_file_push.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_size_t]
        lib.tinyasr_file_push.restype = None

        lib.tinyasr_file_finish.argtypes = [C.c_void_p]
        lib.tinyasr_file_finish.restype = None

        lib.tinyasr_file_next.argtypes = [C.c_void_p]
        lib.tinyasr_file_next.restype = C.c_char_p

        lib.tinyasr_file_free.argtypes = [C.c_void_p]
        lib.tinyasr_file_free.restype = None

        # tinylid.h
        lib.tinylid_load.argtypes = [C.POINTER(C.c_uint8), C.c_size_t]
        lib.tinylid_load.restype = C.c_void_p

        lib.tinylid_free.argtypes = [C.c_void_p]
        lib.tinylid_free.restype = None

        lib.tinylid_set_vad.argtypes = [C.c_void_p, C.POINTER(C.c_uint8), C.c_size_t]
        lib.tinylid_set_vad.restype = C.c_int32

        lib.tinylid_set_threads.argtypes = [C.c_void_p, C.c_uint32]
        lib.tinylid_set_threads.restype = None

        lib.tinylid_detect.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_float),
            C.c_size_t,
            C.c_char_p,
            C.c_char_p,
            C.c_size_t,
            C.POINTER(C.c_float),
        ]
        lib.tinylid_detect.restype = C.c_int32

        self.version = int(lib.tinyasr_version())
        logger.info("Loaded libtinyasr (%s), C-API version=%d", path, self.version)


_LIB_INSTANCE: _TinyAsrLib | None = None


def get_tinyasr_lib() -> _TinyAsrLib:
    global _LIB_INSTANCE
    if _LIB_INSTANCE is not None:
        return _LIB_INSTANCE

    last_err: Exception | None = None
    for candidate in _LIB_CANDIDATES:
        if not candidate:
            continue
        try:
            _LIB_INSTANCE = _TinyAsrLib(candidate)
            return _LIB_INSTANCE
        except OSError as exc:
            last_err = exc
    raise RuntimeError(
        f"libtinyasr.so is not available (set TINYASR_LIB_PATH or rebuild image): {last_err}"
    )


def download_and_gunzip_hf_file(filename: str, dest: Path, *, repo_id: str = TINYASR_HF_REPO) -> Path:
    """Download a .gz asset from HuggingFace and atomically gunzip it to dest."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    gz_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_f, gzip.open(gz_path, "rb") as gz_f:
            shutil.copyfileobj(gz_f, out_f, 1024 * 1024)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


class TinyLidRunner:
    """Wrapper around TinylidModel for spoken language identification."""

    def __init__(self, lid_path: Path, vad_path: Path, threads: int = 4) -> None:
        self._rt = get_tinyasr_lib()
        self._ptr: int | None = None

        lid_bytes = lid_path.read_bytes()
        lid_buf = (C.c_uint8 * len(lid_bytes)).from_buffer_copy(lid_bytes)
        ptr = self._rt.lib.tinylid_load(lid_buf, len(lid_bytes))
        if not ptr:
            raise RuntimeError(f"tinylid_load failed for {lid_path}")
        self._ptr = int(ptr)

        vad_bytes = vad_path.read_bytes()
        vad_buf = (C.c_uint8 * len(vad_bytes)).from_buffer_copy(vad_bytes)
        rc = self._rt.lib.tinylid_set_vad(self._ptr, vad_buf, len(vad_bytes))
        if rc != 0:
            self.close()
            raise RuntimeError(f"tinylid_set_vad failed for {vad_path} (rc={rc})")

        self._rt.lib.tinylid_set_threads(self._ptr, max(1, int(threads)))

    def detect(self, waveform: npt.NDArray[np.float32], candidates: list[str]) -> tuple[str | None, float]:
        if not self._ptr or waveform.size == 0:
            return None, 0.0
        pcm = np.ascontiguousarray(waveform, dtype=np.float32)
        pcm_ptr = pcm.ctypes.data_as(C.POINTER(C.c_float))
        cand_bytes = ",".join(candidates).encode("utf-8") if candidates else None
        lang_buf = C.create_string_buffer(32)
        prob = C.c_float(0.0)
        rc = self._rt.lib.tinylid_detect(
            self._ptr,
            pcm_ptr,
            pcm.size,
            cand_bytes,
            lang_buf,
            len(lang_buf),
            C.byref(prob),
        )
        if rc == 1:
            return lang_buf.value.decode("utf-8", errors="replace"), float(prob.value)
        if rc == 0:
            return None, 0.0
        raise RuntimeError(f"tinylid_detect returned error rc={rc}")

    def close(self) -> None:
        if self._ptr:
            self._rt.lib.tinylid_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


class TinyAsrRunner:
    """Wrapper around tinyasr_models for full-file / chunk transcription."""

    def __init__(self, tzf_path: Path, vad_path: Path, threads: int = 4) -> None:
        self._rt = get_tinyasr_lib()
        self._ptr: int | None = None

        err_buf = C.create_string_buffer(512)
        ptr = self._rt.lib.tinyasr_load_file(
            str(tzf_path).encode("utf-8"),
            str(vad_path).encode("utf-8"),
            err_buf,
            len(err_buf),
        )
        if not ptr:
            reason = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"tinyasr_load_file failed for {tzf_path}: {reason}")
        self._ptr = int(ptr)
        self._rt.lib.tinyasr_set_threads(self._ptr, max(1, int(threads)))

        count = int(self._rt.lib.tinyasr_lang_count(self._ptr))
        self.languages: list[str] = []
        for i in range(count):
            raw = self._rt.lib.tinyasr_lang(self._ptr, i)
            if raw:
                self.languages.append(raw.decode("utf-8", errors="replace"))

    def resolve_language(self, requested: str) -> str | None:
        """Match a requested language code (case-insensitive or base subtag) to this pack."""
        req = requested.strip().lower()
        if not req:
            return None
        for lang in self.languages:
            if lang.lower() == req:
                return lang
        for lang in self.languages:
            if lang.lower().split("-", 1)[0] == req:
                return lang
        return None

    def transcribe(
        self,
        waveform: npt.NDArray[np.float32],
        language: str,
        *,
        beam: int = 0,
        prompt: str | None = None,
    ) -> list[TinyAsrWord]:
        if not self._ptr:
            raise RuntimeError("TinyAsrRunner is closed")

        err_buf = C.create_string_buffer(512)
        f_ptr = self._rt.lib.tinyasr_file_new(
            self._ptr,
            language.encode("utf-8"),
            max(0, int(beam)),
            err_buf,
            len(err_buf),
        )
        if not f_ptr:
            reason = err_buf.value.decode("utf-8", errors="replace")
            raise ValueError(f"tinyasr_file_new failed for language '{language}': {reason}")

        words: list[TinyAsrWord] = []
        try:
            clean_prompt = (prompt or "").strip()
            if clean_prompt:
                self._rt.lib.tinyasr_file_set_context(
                    f_ptr,
                    None,
                    clean_prompt.encode("utf-8"),
                    None,
                    C.c_float(0.0),
                )

            pcm = np.ascontiguousarray(waveform, dtype=np.float32)
            chunk_samples = 16_000  # 1s chunks for bounded sliding window
            for offset in range(0, pcm.size, chunk_samples):
                chunk = pcm[offset : offset + chunk_samples]
                self._rt.lib.tinyasr_file_push(
                    f_ptr,
                    chunk.ctypes.data_as(C.POINTER(C.c_float)),
                    chunk.size,
                )
                self._drain_words(f_ptr, words)

            self._rt.lib.tinyasr_file_finish(f_ptr)
            self._drain_words(f_ptr, words)
        finally:
            self._rt.lib.tinyasr_file_free(f_ptr)

        return words

    def _drain_words(self, f_ptr: int, out: list[TinyAsrWord]) -> None:
        while True:
            raw = self._rt.lib.tinyasr_file_next(f_ptr)
            if not raw:
                break
            items: list[dict[str, Any]] = json.loads(raw.decode("utf-8", errors="replace"))
            for item in items:
                text = str(item.get("text") or "")
                if not text:
                    continue
                out.append(
                    TinyAsrWord(
                        text=text,
                        start=float(item.get("start", 0.0)),
                        end=float(item.get("end", 0.0)),
                        join=bool(item.get("join", False)),
                    )
                )

    def close(self) -> None:
        if self._ptr:
            self._rt.lib.tinyasr_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def join_words(words: list[TinyAsrWord]) -> str:
    """Join TinyASR word tokens respecting `join` flags and punctuation."""
    parts: list[str] = []
    for w in words:
        tok = w.text.strip()
        if not tok:
            continue
        if not parts:
            parts.append(tok)
        elif w.join or tok.startswith(_PUNCT_NO_SPACE_BEFORE):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts).strip()


def group_words_into_segments(
    words: list[TinyAsrWord],
    *,
    max_pause_s: float = 0.8,
    max_segment_s: float = 15.0,
    max_words: int = 30,
) -> list[tuple[float, float, str]]:
    """Group timed words into natural sentence/pause-bounded segments."""
    if not words:
        return []

    segments: list[tuple[float, float, str]] = []
    buf: list[TinyAsrWord] = []

    def _flush() -> None:
        if not buf:
            return
        text = join_words(buf)
        if text:
            start = max(0.0, buf[0].start)
            end = max(start, buf[-1].end)
            segments.append((round(start, 3), round(end, 3), text))
        buf.clear()

    for w in words:
        if w.text in ("\n", "\n\n"):
            _flush()
            continue
        if buf:
            pause = w.start - buf[-1].end
            dur = w.end - buf[0].start
            if pause >= max_pause_s or dur >= max_segment_s or len(buf) >= max_words:
                _flush()
        buf.append(w)
        if w.text.rstrip().endswith(_SENTENCE_END):
            _flush()

    _flush()
    return segments

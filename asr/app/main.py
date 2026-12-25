"""FastAPI OpenAI-compatible Speech-to-Text endpoints for Logos."""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from app.audio import AudioDecodeError, decode_audio_to_16k_mono
from app.config import settings
from app.engines import EngineManager, SegmentOut, TranscriptionOut

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("logos_transcriber.api")

ResponseFormat = Literal["json", "verbose_json", "text", "srt", "vtt"]

manager: EngineManager | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global manager
    manager = EngineManager(settings)
    await asyncio.to_thread(manager.preload_default)
    yield


app = FastAPI(
    title="Logos Transcriber",
    version="2.0.0",
    lifespan=lifespan,
)


def _mgr() -> EngineManager:
    assert manager is not None, "EngineManager not initialized"
    return manager


def _format_ts(seconds: float, *, vtt: bool) -> str:
    ms_total = max(0, round(seconds * 1000))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{hrs:02d}:{mins:02d}:{secs:02d}{sep}{ms:03d}"


def _to_srt(segments: list[SegmentOut]) -> str:
    blocks = [
        f"{i}\n{_format_ts(s.start, vtt=False)} --> {_format_ts(s.end, vtt=False)}\n{s.text}\n"
        for i, s in enumerate(segments, start=1)
    ]
    return "\n".join(blocks)


def _to_vtt(segments: list[SegmentOut]) -> str:
    blocks = [
        f"{_format_ts(s.start, vtt=True)} --> {_format_ts(s.end, vtt=True)}\n{s.text}\n"
        for s in segments
    ]
    return "WEBVTT\n\n" + "\n".join(blocks)


def _format_response(result: TranscriptionOut, fmt: ResponseFormat) -> Response:
    if fmt == "text":
        return PlainTextResponse(result.text)
    if fmt == "srt":
        return PlainTextResponse(_to_srt(result.segments))
    if fmt == "vtt":
        return Response(_to_vtt(result.segments), media_type="text/vtt; charset=utf-8")
    if fmt == "json":
        return JSONResponse({"text": result.text})

    # verbose_json (OpenAI-compatible structure consumed by logos-core)
    return JSONResponse(
        {
            "task": "transcribe",
            "language": result.language,
            "duration": result.duration,
            "text": result.text,
            "segments": [
                {
                    "id": s.id,
                    "seek": 0,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "tokens": [],
                    "temperature": 0.0,
                    "avg_logprob": s.avg_logprob,
                    "compression_ratio": s.compression_ratio,
                    "no_speech_prob": s.no_speech_prob,
                }
                for s in result.segments
            ],
        }
    )


@app.get("/health")
async def health() -> PlainTextResponse:
    return PlainTextResponse("OK")


@app.get("/v1/registry")
async def list_registry() -> dict[str, Any]:
    return {"object": "list", "data": _mgr().list_registry_models()}


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    data = await asyncio.to_thread(_mgr().list_installed_models)
    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id:path}")
async def get_model(model_id: str) -> dict[str, Any]:
    installed, entry, created = await asyncio.to_thread(_mgr().is_model_installed, model_id)
    if not installed:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' is not installed locally. Download it with POST /v1/models/{model_id}",
        )
    return {
        "id": entry.canonical_id,
        "object": "model",
        "created": created,
        "owned_by": entry.owned_by,
        "engine": entry.engine,
        "language": entry.languages,
    }


@app.post("/v1/models/{model_id:path}")
async def download_model_by_path(model_id: str) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(_mgr().download_model, model_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to download model '%s'", model_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/models")
async def download_model_by_body(request: Request) -> dict[str, Any]:
    model_id = ""
    ctype = request.headers.get("content-type", "")
    if "application/json" in ctype:
        body = await request.json()
        model_id = str(body.get("id") or body.get("model") or "").strip()
    else:
        form = await request.form()
        model_id = str(form.get("id") or form.get("model") or "").strip()
    if not model_id:
        raise HTTPException(status_code=400, detail="Missing 'model' or 'id'")
    try:
        return await asyncio.to_thread(_mgr().download_model, model_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to download model '%s'", model_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    file: Annotated[UploadFile, File()],
    model: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    prompt: Annotated[str | None, Form()] = None,
    response_format: Annotated[ResponseFormat, Form()] = "json",
    temperature: Annotated[float, Form()] = 0.0,
    vad_filter: Annotated[bool, Form()] = True,
) -> Response:
    suffix = Path(file.filename or "audio.bin").suffix or ".bin"
    tmp_path: Path | None = None
    t0 = time.monotonic()
    try:
        with tempfile.NamedTemporaryFile(prefix="logos-asr-", suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            await asyncio.to_thread(shutil.copyfileobj, file.file, tmp, 1024 * 1024)

        def _process() -> TranscriptionOut:
            assert tmp_path is not None
            waveform, duration_s = decode_audio_to_16k_mono(tmp_path)
            return _mgr().transcribe(
                waveform,
                duration_s,
                model_id=model,
                language=language,
                prompt=prompt,
                temperature=temperature,
                vad_filter=vad_filter,
            )

        result = await asyncio.to_thread(_process)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        logger.info(
            "Transcribed %.1fs audio in %.0fms (model=%s, lang=%s, segments=%d, chars=%d)",
            result.duration,
            elapsed_ms,
            model or settings.asr_model,
            result.language or "-",
            len(result.segments),
            len(result.text),
        )
        return _format_response(result, response_format)
    except AudioDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

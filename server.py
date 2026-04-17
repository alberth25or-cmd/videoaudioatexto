#!/usr/bin/env python3
"""
server.py — Web interface for the Audio Transcriber.
Run: py -3.13 server.py
Then open: http://localhost:8000
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import uuid
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*symlinks.*")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv
from fastapi import FastAPI, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

# Always resolve .env from the project folder, not the working directory
load_dotenv(Path(__file__).parent / ".env")

app = FastAPI(title="Audio Transcriber")

# ── Job store ──────────────────────────────────────────────────────────────
# job_id → {"status": str, "logs": list, "result": dict|None, "error": str|None}
_jobs: dict = {}
_jobs_lock = threading.Lock()


# ── Static files ───────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# ── API ────────────────────────────────────────────────────────────────────

@app.post("/api/transcribe")
async def start_transcription(
    file: UploadFile,
    model: str = Form("medium"),
    no_diarization: bool = Form(False),
    speakers: str = Form(""),
    max_speakers: int = Form(10),
    clean_text: bool = Form(False),
    aggressive_clean: bool = Form(False),
    merge_gap: float = Form(1.5),
):
    job_id = str(uuid.uuid4())

    # Save uploaded file to a temp path
    suffix = Path(file.filename).suffix or ".mp3"
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        content = await file.read()
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(content)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)

    with _jobs_lock:
        _jobs[job_id] = {
            "status": "processing",
            "filename": file.filename,
            "logs": [],
            "result": None,
            "error": None,
        }

    num_speakers = int(speakers) if speakers.strip().isdigit() else None

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, tmp_path, model, no_diarization,
              num_speakers, max_speakers, clean_text, aggressive_clean, merge_gap),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    with _jobs_lock:
        job = dict(_jobs.get(job_id, {}))
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return job


# ── Background processing ──────────────────────────────────────────────────

def _log(job_id: str, msg: str) -> None:
    with _jobs_lock:
        _jobs[job_id]["logs"].append(msg)
    print(f"[{job_id[:8]}] {msg}", flush=True)


def _run_job(
    job_id: str,
    audio_path: str,
    model: str,
    no_diarization: bool,
    num_speakers: int | None,
    max_speakers: int,
    clean_text: bool,
    aggressive_clean: bool,
    merge_gap: float,
) -> None:
    wav_path: str | None = None
    hf_token = os.getenv("HUGGINGFACE_TOKEN")

    try:
        # ── Step 1: Convert audio ────────────────────────────────────────
        _log(job_id, "Convirtiendo audio a 16 kHz mono WAV...")
        from audio_processor import convert_to_wav, get_duration

        wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(wav_fd)
        convert_to_wav(audio_path, wav_path)

        duration = get_duration(wav_path)
        if duration:
            m, s = divmod(int(duration), 60)
            _log(job_id, f"Duracion: {m}m {s}s")

        # ── Detectar API disponible ──────────────────────────────────────
        from dotenv import load_dotenv as _ld
        _ld(Path(__file__).parent / ".env", override=False)
        assemblyai_key = os.getenv("ASSEMBLYAI_API_KEY")
        groq_key       = os.getenv("GROQ_API_KEY")

        # ── Ruta A: AssemblyAI (transcripcion + diarizacion en la nube) ──
        if assemblyai_key:
            _log(job_id, "Usando AssemblyAI — transcripcion + speakers en la nube...")
            if duration:
                mins = int(duration // 60)
                _log(job_id, f"Audio de {mins} min. Tiempo estimado: {max(1, mins // 15)}-{max(2, mins // 10)} min.")

            from transcriber import transcribe_assemblyai

            result_aai = transcribe_assemblyai(
                wav_path,
                api_key        = assemblyai_key,
                num_speakers   = num_speakers,
                no_diarization = no_diarization,
                log_fn         = lambda msg: _log(job_id, msg),
            )
            lang     = result_aai["language"]
            segments = result_aai["segments"]

            segments = _merge_aai_segments(segments)
            _log(job_id, f"Segmentos tras fusion: {len(segments)}")

            if clean_text or aggressive_clean:
                from text_cleaner import clean_segments
                segments = clean_segments(segments, language=lang, aggressive=aggressive_clean)
                segments = [s for s in segments if s["text"].strip()]
                _log(job_id, "Limpieza de muletillas aplicada.")

        # ── Ruta B: Groq + pyannote local ────────────────────────────────
        else:
            if groq_key:
                _log(job_id, "Usando Groq API (whisper-large-v3)...")
                if duration and duration > 3600:
                    _log(job_id, f"Audio largo: se pausara automaticamente si alcanza el limite de Groq.")
            else:
                _log(job_id, f"Usando Whisper '{model}' local...")

            from transcriber import transcribe
            transcription = transcribe(wav_path, model_size=model, device="cpu")
            lang = transcription["language"]
            conf = transcription["language_probability"]
            _log(job_id, f"Idioma detectado: {lang.upper()} (confianza {conf:.0%})")

            diar_segments: list = []
            if no_diarization:
                _log(job_id, "Identificacion de speakers omitida.")
            elif not hf_token:
                _log(job_id, "Sin token HuggingFace — omitiendo diarizacion.")
            else:
                _log(job_id, "Identificando speakers con pyannote...")
                from diarizer import diarize
                diar_segments = diarize(wav_path, hf_token=hf_token,
                                        num_speakers=num_speakers, max_speakers=max_speakers)
                _log(job_id, f"Speakers identificados: {len({s['speaker'] for s in diar_segments})}")

            from merger import merge_segments
            from text_cleaner import clean_segments
            segments = merge_segments(transcription, diar_segments, merge_gap=merge_gap)

            if clean_text or aggressive_clean:
                segments = clean_segments(segments, language=lang, aggressive=aggressive_clean)
                segments = [s for s in segments if s["text"].strip()]
                _log(job_id, "Limpieza de muletillas aplicada.")

            conf = transcription.get("language_probability", 0.99)

        result = {
            "metadata": {
                "source_file":        Path(audio_path).name,
                "language":           lang,
                "language_confidence": round(locals().get("conf", 0.99), 4),
                "model":              "assemblyai" if assemblyai_key else model,
                "speaker_count":      len({s["speaker"] for s in segments}),
                "segment_count":      len(segments),
                "duration_seconds":   round(duration, 1) if duration else None,
            },
            "segments": segments,
        }

        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result"] = result

        _log(job_id, f"Listo. {len(segments)} segmentos generados.")

    except Exception as exc:
        import traceback
        traceback.print_exc()
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)
        _log(job_id, f"ERROR: {exc}")

    finally:
        for p in filter(None, [audio_path, wav_path]):
            try:
                os.unlink(p)
            except OSError:
                pass


# ── AssemblyAI segment merger ──────────────────────────────────────────────

def _merge_aai_segments(segments: list, max_gap_s: int = 4) -> list:
    """Merge consecutive same-speaker segments with a gap <= max_gap_s seconds."""
    if not segments:
        return segments

    def to_s(t: str) -> int:
        h, m, s = map(int, t.split(":"))
        return h * 3600 + m * 60 + s

    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = to_s(seg["start"]) - to_s(prev["end"])
        if seg["speaker"] == prev["speaker"] and gap <= max_gap_s:
            prev["end"] = seg["end"]
            prev["text"] = prev["text"].rstrip() + " " + seg["text"].lstrip()
        else:
            merged.append(dict(seg))
    return merged


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print("=" * 52)
    print("  Audio Transcriber — Interfaz Web")
    print("  Abre en tu navegador: http://localhost:8000")
    print("=" * 52)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")

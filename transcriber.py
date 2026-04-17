"""
transcriber.py
--------------
Transcribes audio using one of three backends, selected automatically:

  1. AssemblyAI  (if ASSEMBLYAI_API_KEY is set in .env)  ← RECOMENDADO
     - Transcripcion + diarizacion en la nube
     - Sin limite de horas, ~10-15 min para audios largos
     - $50 credito gratis al registrarse

  2. Groq API  (if GROQ_API_KEY is set in .env)
     - Cloud-based, whisper-large-v3, muy rapido
     - Limite: 120 min/hora en free tier

  3. faster-whisper  (fallback local)
     - Sin API key, funciona offline, lento en CPU
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path


# ── Public entry point ─────────────────────────────────────────────────────

def transcribe(
    audio_path: str,
    model_size: str = "medium",
    device: str = "cpu",
) -> dict:
    # Load .env explicitly so GROQ_API_KEY is always available,
    # regardless of how or from where the server was started.
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env", override=False)
    """
    Transcribe audio. Automatically uses Groq if GROQ_API_KEY is present,
    otherwise falls back to local faster-whisper.

    Returns:
        {
          "language": "es",
          "language_probability": 0.99,
          "segments": [{"start": float, "end": float, "text": str, "words": list}]
        }
    """
    groq_key = os.getenv("GROQ_API_KEY")

    if groq_key:
        print("  Usando Groq API (whisper-large-v3) — procesamiento en la nube...")
        return _transcribe_groq(audio_path, groq_key)
    else:
        print("  Sin GROQ_API_KEY — usando faster-whisper local...")
        return _transcribe_local(audio_path, model_size, device)


# ── Groq backend ───────────────────────────────────────────────────────────

_GROQ_MAX_BYTES = 24 * 1024 * 1024   # 24 MB (Groq limit is 25 MB, keep margin)
_CHUNK_SECONDS  = 600                  # 10-minute chunks


def _parse_wait_seconds(error_msg: str) -> int:
    """Extract wait time from Groq rate-limit error message."""
    import re
    m = re.search(r'try again in (\d+)m(\d+)s', str(error_msg))
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = re.search(r'try again in (\d+)s', str(error_msg))
    if m:
        return int(m.group(1))
    return 65  # default fallback


def _groq_transcribe_with_retry(client, chunk_path: str, max_retries: int = 10):
    """Send one chunk to Groq, retrying automatically on rate-limit (429)."""
    import time

    for attempt in range(max_retries):
        try:
            with open(chunk_path, "rb") as fh:
                return client.audio.transcriptions.create(
                    file                    = (Path(chunk_path).name, fh.read()),
                    model                   = "whisper-large-v3",
                    response_format         = "verbose_json",
                    timestamp_granularities = ["segment"],
                )
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "rate_limit" in msg.lower():
                wait = _parse_wait_seconds(msg) + 5   # +5s safety margin
                mins, secs = divmod(wait, 60)
                print(
                    f"  Limite de tasa alcanzado. "
                    f"Esperando {mins}m {secs}s antes de reintentar "
                    f"(intento {attempt + 1}/{max_retries})..."
                )
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Groq rate limit: se agotaron {max_retries} reintentos.")


def _transcribe_groq(audio_path: str, api_key: str) -> dict:
    from groq import Groq

    client   = Groq(api_key=api_key)
    filesize = os.path.getsize(audio_path)

    if filesize <= _GROQ_MAX_BYTES:
        chunks     = [(audio_path, 0.0)]
        own_chunks = False
        print(f"  Archivo: {filesize / 1048576:.1f} MB — enviando directamente.")
    else:
        print(f"  Archivo: {filesize / 1048576:.1f} MB — partiendo en segmentos de 10 min...")
        chunks     = _split_audio(audio_path, _CHUNK_SECONDS)
        own_chunks = True
        print(f"  Segmentos creados: {len(chunks)}")

    all_segments: list[dict] = []
    language  = None
    lang_prob = 0.99   # whisper-large-v3 is high-confidence by default

    for i, (chunk_path, offset) in enumerate(chunks, 1):
        if len(chunks) > 1:
            m = int(offset // 60)
            print(f"  Transcribiendo segmento {i}/{len(chunks)} (desde {m}m)...")

        result = _groq_transcribe_with_retry(client, chunk_path)

        if language is None:
            language = getattr(result, "language", None) or "unknown"

        for seg in (result.segments or []):
            # Groq SDK may return dicts or objects depending on version
            if isinstance(seg, dict):
                start, end, text = seg["start"], seg["end"], seg["text"]
            else:
                start, end, text = seg.start, seg.end, seg.text
            all_segments.append({
                "start": round(start + offset, 3),
                "end":   round(end   + offset, 3),
                "text":  text.strip(),
                "words": [],
            })

    if own_chunks:
        for path, _ in chunks:
            try:
                os.unlink(path)
            except OSError:
                pass

    language = _normalize_language(language)
    print(f"  Idioma detectado: {language.upper()}")
    print(f"  Segmentos producidos: {len(all_segments)}")

    return {
        "language":             language,
        "language_probability": lang_prob,
        "segments":             all_segments,
    }


# Groq sometimes returns full language names instead of ISO codes
_LANG_MAP = {
    "spanish": "es", "english": "en", "french": "fr", "german": "de",
    "portuguese": "pt", "italian": "it", "dutch": "nl", "russian": "ru",
    "chinese": "zh", "japanese": "ja", "korean": "ko", "arabic": "ar",
    "hindi": "hi", "turkish": "tr", "polish": "pl", "swedish": "sv",
}

def _normalize_language(lang: str | None) -> str:
    if not lang:
        return "unknown"
    lower = lang.lower().strip()
    return _LANG_MAP.get(lower, lower)


def _split_audio(wav_path: str, chunk_seconds: int) -> list[tuple[str, float]]:
    """
    Split a WAV file into FLAC chunks of `chunk_seconds` each.
    FLAC is lossless but much smaller than WAV, keeping chunks under 25 MB.
    Returns list of (chunk_path, start_offset_seconds).
    """
    from audio_processor import get_duration

    duration = get_duration(wav_path)
    if duration <= 0:
        # ffprobe failed — estimate from file size (16kHz mono 16-bit = 32 KB/s)
        duration = os.path.getsize(wav_path) / 32000

    chunks: list[tuple[str, float]] = []
    offset = 0.0

    while offset < duration:
        fd, chunk_path = tempfile.mkstemp(suffix=".flac")
        os.close(fd)

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i",  wav_path,
                "-ss", str(offset),
                "-t",  str(chunk_seconds),
                "-ar", "16000",
                "-ac", "1",
                "-c:a", "flac",
                chunk_path,
            ],
            capture_output=True,
            check=True,
        )

        chunks.append((chunk_path, offset))
        offset += chunk_seconds

    return chunks


# ── Local faster-whisper backend ───────────────────────────────────────────

def _transcribe_local(
    audio_path: str,
    model_size: str,
    device: str,
) -> dict:
    from faster_whisper import WhisperModel

    compute_type = "float16" if device == "cuda" else "int8"

    print(f"  Cargando Whisper '{model_size}' en {device} ({compute_type})...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    print("  Transcribiendo (puede tardar en CPU para archivos largos)...")
    segments_iter, info = model.transcribe(
        audio_path,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 400},
    )

    result_segments: list[dict] = []
    for seg in segments_iter:
        result_segments.append({
            "start": seg.start,
            "end":   seg.end,
            "text":  seg.text.strip(),
            "words": [
                {"word": w.word, "start": w.start, "end": w.end}
                for w in (seg.words or [])
            ],
        })

    print(f"  Idioma detectado: {info.language.upper()} (confianza {info.language_probability:.0%})")
    print(f"  Segmentos producidos: {len(result_segments)}")

    return {
        "language":             info.language,
        "language_probability": round(info.language_probability, 4),
        "segments":             result_segments,
    }


# ── AssemblyAI backend (transcription + diarization in one API call) ───────

def transcribe_assemblyai(
    audio_path: str,
    api_key: str,
    num_speakers: int | None = None,
    no_diarization: bool = False,
    log_fn=None,
) -> dict:
    """
    Transcribe and diarize using AssemblyAI.
    Handles upload, transcription, and speaker identification in one call.

    Returns:
        {
          "language": "es",
          "language_probability": 0.99,
          "segments": [{"speaker": "Speaker 1", "start": "00:00:01", "end": "00:00:05", "text": "..."}],
          "source": "assemblyai"
        }
    """
    import time
    import assemblyai as aai

    def _log(msg):
        print(f"  {msg}")
        if log_fn:
            log_fn(msg)

    aai.settings.api_key = api_key

    config = aai.TranscriptionConfig(
        speech_models     = ["universal-3-pro"],
        speaker_labels    = not no_diarization,
        speakers_expected = num_speakers,
        language_detection= True,
    )

    _log("Subiendo audio y procesando en AssemblyAI (espera sin cerrar la ventana)...")
    transcriber = aai.Transcriber()

    # Run in a thread so we can log elapsed time while waiting
    import threading
    result_holder: list = []
    error_holder:  list = []

    def _do_transcribe():
        try:
            result_holder.append(transcriber.transcribe(audio_path, config=config))
        except Exception as exc:
            error_holder.append(exc)

    t = threading.Thread(target=_do_transcribe, daemon=True)
    t.start()
    elapsed = 0
    while t.is_alive():
        time.sleep(10)
        elapsed += 10
        _log(f"Procesando en AssemblyAI... {elapsed // 60}m {elapsed % 60}s")
    t.join()

    if error_holder:
        raise error_holder[0]

    transcript = result_holder[0]

    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(f"AssemblyAI error: {transcript.error}")

    lang = transcript.language_code or "unknown"
    _log(f"Idioma detectado: {lang.upper()}")

    # Build segments from utterances (speaker-labeled chunks)
    segments: list[dict] = []
    speaker_map: dict[str, str] = {}
    counter = 1

    source = transcript.utterances or []

    for utt in source:
        raw = utt.speaker or "?"
        if raw not in speaker_map:
            speaker_map[raw] = f"Speaker {counter}"
            counter += 1
        segments.append({
            "speaker": speaker_map[raw],
            "start":   _ms_to_hms(utt.start),
            "end":     _ms_to_hms(utt.end),
            "text":    utt.text.strip(),
        })

    # Fallback: if no utterances (e.g. no_diarization=True), use words/sentences
    if not segments and transcript.text:
        segments.append({
            "speaker": "Speaker 1",
            "start":   "00:00:00",
            "end":     _ms_to_hms(transcript.words[-1].end if transcript.words else 0),
            "text":    transcript.text.strip(),
        })

    _log(f"Speakers identificados: {len(speaker_map) or 1}")
    _log(f"Segmentos generados: {len(segments)}")

    return {
        "language":             lang,
        "language_probability": 0.99,
        "segments":             segments,
        "source":               "assemblyai",
    }


def _ms_to_hms(ms: int | None) -> str:
    """Convert milliseconds to HH:MM:SS string."""
    if not ms:
        return "00:00:00"
    s   = ms // 1000
    h   = s // 3600
    m   = (s % 3600) // 60
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:02d}"

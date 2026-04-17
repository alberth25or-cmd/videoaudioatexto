#!/usr/bin/env python3
"""
transcribe.py — CLI entry point
================================
Transcribe audio with speaker diarization.

Usage:
  python transcribe.py audio.mp3
  python transcribe.py audio.mp3 --model large-v3 --output result.json
  python transcribe.py audio.mp3 --no-diarization
  python transcribe.py audio.mp3 --speakers 2 --clean-text
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

# Suppress noisy but harmless warnings from pyannote / HuggingFace / torchcodec
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*symlinks.*")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv

from audio_processor import convert_to_wav, get_duration
from diarizer import diarize
from merger import merge_segments
from text_cleaner import clean_segments
from transcriber import transcribe


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Local audio transcription with speaker diarization (100% free, offline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic — with speaker diarization
  python transcribe.py interview.mp3

  # Specify output file and Whisper model
  python transcribe.py audio.wav --model large-v3 --output transcript.json

  # Skip diarization (no HuggingFace token needed)
  python transcribe.py lecture.m4a --no-diarization

  # Two-speaker interview, clean filler words
  python transcribe.py podcast.mp3 --speakers 2 --clean-text

  # Group recording — let pyannote find up to 8 speakers automatically
  python transcribe.py reunion.mp3 --max-speakers 8

  # Large panel (known count)
  python transcribe.py panel.mp3 --speakers 6

  # GPU inference
  python transcribe.py long_audio.mp3 --device cuda --model large-v3
        """,
    )

    parser.add_argument(
        "audio",
        help="Input audio file (mp3, wav, m4a, flac, ogg, aac, …)",
    )
    parser.add_argument(
        "--model", "-m",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size. Larger = slower but more accurate. (default: medium)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output JSON file path. Default: <audio_stem>_transcript.json",
    )
    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="Skip speaker diarization. Faster; no HuggingFace token needed.",
    )
    parser.add_argument(
        "--speakers",
        type=int,
        default=None,
        metavar="N",
        help="Exact number of speakers (improves diarization accuracy when known).",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        metavar="N",
        help="Minimum number of speakers expected (default: 1).",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        metavar="N",
        help="Maximum number of speakers expected (default: 10). "
             "Raise for large groups, e.g. --max-speakers 20.",
    )
    parser.add_argument(
        "--clean-text",
        action="store_true",
        help="Remove hesitation sounds (uh, um, eh, mm…) from transcript.",
    )
    parser.add_argument(
        "--aggressive-clean",
        action="store_true",
        help="Also remove contextual fillers (o sea, you know…). Implies --clean-text.",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.5,
        metavar="SEC",
        help="Merge same-speaker segments separated by <= SEC seconds. (default: 1.5, 0 = off)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device. 'auto' detects CUDA if available. (default: auto)",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        metavar="TOKEN",
        help="HuggingFace access token (overrides HUGGINGFACE_TOKEN env var).",
    )
    parser.add_argument(
        "--keep-wav",
        action="store_true",
        help="Keep the temporary processed WAV file (useful for debugging).",
    )

    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    load_dotenv()
    args = _build_parser().parse_args()

    # --- Validate input file ------------------------------------------------
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: file not found — {audio_path}", file=sys.stderr)
        return 1

    # --- Resolve output path ------------------------------------------------
    output_path = args.output or f"{audio_path.stem}_transcript.json"

    # --- HuggingFace token --------------------------------------------------
    hf_token = args.hf_token or os.getenv("HUGGINGFACE_TOKEN")

    if not args.no_diarization and not hf_token:
        print(
            "\nHuggingFace token is required for speaker diarization.\n"
            "\nOptions:\n"
            "  1. Add HUGGINGFACE_TOKEN=hf_... to a .env file in this directory\n"
            "  2. Pass --hf-token YOUR_TOKEN on the command line\n"
            "  3. Use --no-diarization to skip speaker identification\n"
            "\nGet a free token at: https://huggingface.co/settings/tokens\n"
            "Then accept model terms at:\n"
            "  https://huggingface.co/pyannote/speaker-diarization-3.1\n"
            "  https://huggingface.co/pyannote/segmentation-3.0",
            file=sys.stderr,
        )
        return 1

    # --- Device selection ---------------------------------------------------
    device = _resolve_device(args.device)

    print("=" * 60)
    print(f"  Source : {audio_path.name}")
    print(f"  Model  : {args.model}  |  Device: {device}")
    print(f"  Output : {output_path}")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # Step 1 — Convert audio to 16 kHz mono WAV
    # -------------------------------------------------------------------------
    print("\n[1/4] Converting audio to 16 kHz mono WAV...")

    tmp_wav_fd, tmp_wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_wav_fd)

    try:
        convert_to_wav(str(audio_path), tmp_wav_path)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        _cleanup(tmp_wav_path, args.keep_wav)
        return 1

    duration = get_duration(tmp_wav_path)
    if duration:
        print(f"  Duration: {_fmt_duration(duration)}")

    # -------------------------------------------------------------------------
    # Step 2 — Transcribe with Whisper
    # -------------------------------------------------------------------------
    print(f"\n[2/4] Transcribing with Whisper ({args.model})...")

    try:
        transcription = transcribe(tmp_wav_path, model_size=args.model, device=device)
    except Exception as exc:
        print(f"Transcription error: {exc}", file=sys.stderr)
        _cleanup(tmp_wav_path, args.keep_wav)
        return 1

    if not transcription["segments"]:
        print("Warning: no speech detected in audio.", file=sys.stderr)

    # -------------------------------------------------------------------------
    # Step 3 — Speaker diarization
    # -------------------------------------------------------------------------
    diar_segments: list[dict] = []

    if args.no_diarization:
        print("\n[3/4] Skipping diarization (--no-diarization).")
    else:
        print("\n[3/4] Running speaker diarization (pyannote)...")
        try:
            diar_segments = diarize(
                tmp_wav_path,
                hf_token=hf_token,
                num_speakers=args.speakers,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
            )
        except Exception as exc:
            print(f"Warning: diarization failed — {exc}", file=sys.stderr)
            print("Continuing without speaker identification.", file=sys.stderr)

    # -------------------------------------------------------------------------
    # Step 4 — Merge transcription + diarization
    # -------------------------------------------------------------------------
    print("\n[4/4] Merging and assembling output...")

    segments = merge_segments(
        transcription,
        diar_segments,
        merge_gap=args.merge_gap,
    )

    # Optional text cleaning
    if args.clean_text or args.aggressive_clean:
        lang = transcription.get("language", "es")
        segments = clean_segments(
            segments,
            language=lang,
            aggressive=args.aggressive_clean,
        )
        mode = "aggressive" if args.aggressive_clean else "standard"
        print(f"  Text cleaning applied ({mode}, language={lang})")

    # Remove empty segments that may result from aggressive cleaning
    segments = [s for s in segments if s["text"].strip()]

    # -------------------------------------------------------------------------
    # Build output JSON
    # -------------------------------------------------------------------------
    output = {
        "metadata": {
            "source_file": audio_path.name,
            "language": transcription.get("language", "unknown"),
            "language_confidence": transcription.get("language_probability", 0),
            "model": args.model,
            "speaker_count": len({s["speaker"] for s in segments}),
            "segment_count": len(segments),
            "duration_seconds": round(duration, 1) if duration else None,
        },
        "segments": segments,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    speaker_count = output["metadata"]["speaker_count"]
    print("\n" + "=" * 60)
    print(f"  Done!  Saved to: {output_path}")
    print(f"  Language : {output['metadata']['language']}")
    print(f"  Speakers : {speaker_count}")
    print(f"  Segments : {len(segments)}")
    print("=" * 60)

    _cleanup(tmp_wav_path, args.keep_wav)
    return 0


def _cleanup(path: str, keep: bool) -> None:
    if not keep:
        try:
            os.unlink(path)
        except OSError:
            pass
    else:
        print(f"  Temp WAV kept at: {path}")


if __name__ == "__main__":
    sys.exit(main())

"""
audio_processor.py
------------------
Handles audio loading and conversion to 16 kHz mono WAV,
the format expected by both Whisper and pyannote.
Requires ffmpeg to be installed and available in PATH.
"""

import json
import subprocess
import sys
from pathlib import Path


SUPPORTED_FORMATS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".mp4", ".mkv", ".avi", ".mov", ".webm"}


def check_ffmpeg() -> bool:
    """Return True if ffmpeg is available in PATH."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def convert_to_wav(input_path: str, output_path: str) -> str:
    """
    Convert any audio/video file to 16 kHz mono WAV using ffmpeg.

    Args:
        input_path:  Path to the source audio file.
        output_path: Destination path for the WAV file.

    Returns:
        output_path on success.

    Raises:
        RuntimeError: If ffmpeg is missing or conversion fails.
    """
    if not check_ffmpeg():
        print(
            "\nffmpeg not found. Install it and add it to your PATH:\n"
            "  Windows : https://ffmpeg.org/download.html  (add bin/ to PATH)\n"
            "  macOS   : brew install ffmpeg\n"
            "  Linux   : sudo apt install ffmpeg\n",
            file=sys.stderr,
        )
        raise RuntimeError("ffmpeg not available")

    input_path = str(input_path)
    suffix = Path(input_path).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {suffix}. Supported: {SUPPORTED_FORMATS}")

    cmd = [
        "ffmpeg",
        "-y",               # overwrite output without asking
        "-i", input_path,
        "-ar", "16000",     # sample rate required by Whisper / pyannote
        "-ac", "1",         # mono
        "-c:a", "pcm_s16le",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (code {result.returncode}):\n{result.stderr[-2000:]}"
        )

    return output_path


def get_duration(audio_path: str) -> float:
    """Return audio duration in seconds, or 0 if ffprobe is unavailable."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        audio_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        return float(data.get("format", {}).get("duration", 0))
    except Exception:
        return 0.0

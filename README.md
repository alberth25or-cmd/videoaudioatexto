# Audio Transcriber — Local, 100% Free

Transcribe audio files locally using:
- **faster-whisper** — fast open-source speech recognition (4x faster than original Whisper)
- **pyannote.audio 3.x** — speaker diarization (who spoke when)

Everything runs on your machine. No API keys, no cloud, no cost.

---

## Project Structure

```
transcribe audio/
├── transcribe.py        # CLI entry point
├── audio_processor.py   # Audio conversion (ffmpeg wrapper)
├── transcriber.py       # Whisper transcription
├── diarizer.py          # pyannote speaker diarization
├── merger.py            # Align transcription + diarization
├── text_cleaner.py      # Filler-word removal
├── requirements.txt
├── .env.example
└── README.md
```

---

## Installation

### 1. System requirements

- Python 3.9 or newer
- **ffmpeg** (required for audio conversion)

Install ffmpeg:

| OS | Command |
|----|---------|
| Windows | Download from https://ffmpeg.org/download.html, add `bin/` to PATH |
| macOS | `brew install ffmpeg` |
| Ubuntu/Debian | `sudo apt install ffmpeg` |

Verify: `ffmpeg -version`

---

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

---

### 3. Install PyTorch

Choose the version for your hardware:

```bash
# CPU only (default — works everywhere)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# CUDA 12.1 (GPU — much faster for long files)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Configure HuggingFace token (for speaker diarization)

> Skip this step if you plan to always use `--no-diarization`.

1. Create a free account at https://huggingface.co
2. Accept model terms (click "Agree and access repository"):
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Generate a token at https://huggingface.co/settings/tokens (read-only is enough)
4. Copy `.env.example` to `.env` and paste your token:

```bash
cp .env.example .env
# Edit .env and set HUGGINGFACE_TOKEN=hf_your_token_here
```

---

## Usage

### Basic — with speaker diarization

```bash
python transcribe.py interview.mp3
```

### Skip diarization (no HuggingFace token needed)

```bash
python transcribe.py lecture.mp3 --no-diarization
```

### Custom output file and model

```bash
python transcribe.py audio.wav --model large-v3 --output result.json
```

### Two-speaker interview, clean filler words

```bash
python transcribe.py podcast.mp3 --speakers 2 --clean-text
```

### GPU inference (fastest)

```bash
python transcribe.py long_recording.mp3 --device cuda --model large-v3
```

---

## All Options

```
positional arguments:
  audio                  Input audio file (mp3, wav, m4a, flac, ogg, aac…)

options:
  --model, -m            Whisper model size: tiny|base|small|medium|large-v2|large-v3
                         (default: medium)
  --output, -o           Output JSON path (default: <audio_stem>_transcript.json)
  --no-diarization       Skip speaker identification
  --speakers N           Exact number of speakers (improves accuracy)
  --min-speakers N       Minimum number of speakers
  --max-speakers N       Maximum number of speakers
  --clean-text           Remove hesitation sounds (uh, um, eh, mm…)
  --aggressive-clean     Also remove contextual fillers (o sea, you know…)
  --merge-gap SEC        Merge same-speaker segments <= SEC apart (default: 1.5)
  --device               auto|cpu|cuda (default: auto)
  --hf-token TOKEN       HuggingFace token (overrides .env)
  --keep-wav             Keep the temporary processed WAV file
```

---

## Output Format

The output is a JSON file with this structure:

```json
{
  "metadata": {
    "source_file": "interview.mp3",
    "language": "es",
    "language_confidence": 0.9987,
    "model": "medium",
    "speaker_count": 2,
    "segment_count": 34,
    "duration_seconds": 312.4
  },
  "segments": [
    {
      "speaker": "Speaker 1",
      "start": "00:00:01",
      "end": "00:00:08",
      "text": "Buenos días, gracias por estar aquí."
    },
    {
      "speaker": "Speaker 2",
      "start": "00:00:09",
      "end": "00:00:14",
      "text": "El placer es mío."
    }
  ]
}
```

To extract just the segments array (e.g. with jq):

```bash
jq .segments interview_transcript.json
```

---

## Model Size Guide

| Model | Disk | VRAM | Speed (CPU) | Accuracy |
|-------|------|------|-------------|----------|
| tiny | 75 MB | 1 GB | Very fast | Low |
| base | 145 MB | 1 GB | Fast | OK |
| small | 465 MB | 2 GB | Moderate | Good |
| **medium** | 1.5 GB | 5 GB | Slow | **Very good** |
| large-v2 | 3 GB | 10 GB | Very slow | Excellent |
| large-v3 | 3 GB | 10 GB | Very slow | Best |

Recommendation: start with `medium`. Use `large-v3` with GPU for production.

---

## Tips for Better Accuracy

### Transcription accuracy
- Use `--model large-v3` with a GPU for best results
- Record in a quiet environment; background noise degrades accuracy significantly
- Provide `--speakers N` when you know the exact speaker count
- Ensure the audio is clear and not too compressed

### Speaker diarization accuracy
- Diarization works best when speakers have non-overlapping speech
- Use `--speakers N` to lock in the count when known
- For 2-person interviews, `--speakers 2` helps a lot
- Very short speaker turns (< 1 second) may be misassigned

### Text cleaning
- `--clean-text` removes only safe hesitation sounds (uh, um, mm, eh…)
- `--aggressive-clean` additionally removes contextual fillers; review output carefully as it may occasionally remove meaningful words

### Performance
- On CPU, expect ~1x real-time with `medium` (3-min audio takes ~3 min)
- On GPU (CUDA), `large-v3` runs at ~5-10x real-time
- `--no-diarization` saves significant time when speaker IDs aren't needed

---

## Troubleshooting

**ffmpeg not found**
Add ffmpeg to your system PATH and restart your terminal.

**CUDA out of memory**
Use a smaller model or switch to `--device cpu`.

**pyannote 401 / authentication error**
- Verify your token at https://huggingface.co/settings/tokens
- Make sure you accepted both model terms pages

**No speech detected**
The VAD filter may be too aggressive. Try passing `--keep-wav` and checking the converted file with a media player.

**Wrong language detected**
Whisper auto-detects language from the first 30 seconds. If incorrect, the transcription quality may drop for non-English audio. Ensure the first 30 seconds contain clear speech.

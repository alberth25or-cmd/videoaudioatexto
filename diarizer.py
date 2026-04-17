"""
diarizer.py
-----------
Runs speaker diarization with pyannote.audio 3.x.

Requirements (one-time setup):
  1. Create a free account at https://huggingface.co
  2. Accept model terms at:
       https://huggingface.co/pyannote/speaker-diarization-3.1
       https://huggingface.co/pyannote/segmentation-3.0
  3. Generate a token at https://huggingface.co/settings/tokens
  4. Add HUGGINGFACE_TOKEN=<your_token> to .env
"""

from __future__ import annotations


def diarize(
    audio_path: str,
    hf_token: str,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[dict]:
    """
    Run speaker diarization on a 16 kHz mono WAV file.

    Args:
        audio_path:    Path to processed audio (16 kHz mono WAV).
        hf_token:      HuggingFace access token.
        num_speakers:  Exact number of speakers (overrides min/max when set).
        min_speakers:  Minimum expected speakers (default: 1).
        max_speakers:  Maximum expected speakers (default: 10).
                       Increase for group recordings with many voices.

    Returns:
        List of dicts: [{"start": float, "end": float, "speaker": "SPEAKER_00"}, ...]
    """
    import torch
    from pyannote.audio import Pipeline

    import torchaudio

    print("  Loading pyannote speaker-diarization-3.1 pipeline...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = pipeline.to(device)
    print(f"  Running diarization on {device}...")

    # Build speaker count hints for the pipeline.
    # When the exact count is unknown we pass min/max so pyannote's clustering
    # step is free to find all voices up to max_speakers.
    # Default max_speakers=10 prevents the model from artificially capping at
    # 2-3 speakers on recordings with many participants.
    params: dict = {}
    if num_speakers is not None:
        params["num_speakers"] = num_speakers
        print(f"  Speaker count locked to {num_speakers}.")
    else:
        effective_min = min_speakers if min_speakers is not None else 1
        effective_max = max_speakers if max_speakers is not None else 10
        params["min_speakers"] = effective_min
        params["max_speakers"] = effective_max
        print(f"  Speaker range: {effective_min}–{effective_max} (auto-detect).")

    # Pre-load audio with torchaudio and pass as tensor dict.
    # This bypasses the torchcodec DLL issue on Windows — pyannote's built-in
    # file decoder (torchcodec) requires full-shared FFmpeg DLLs which are
    # not always available; torchaudio can load WAV directly without them.
    waveform, sample_rate = torchaudio.load(audio_path)
    audio_input = {"waveform": waveform, "sample_rate": sample_rate}

    diarization = pipeline(audio_input, **params)

    segments: list[dict] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append(
            {
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker,  # e.g. "SPEAKER_00"
            }
        )

    unique_speakers = sorted({s["speaker"] for s in segments})
    print(f"  Speakers detected: {len(unique_speakers)}")
    for spk in unique_speakers:
        total = sum(
            s["end"] - s["start"] for s in segments if s["speaker"] == spk
        )
        print(f"    {spk}: {total:.1f}s total speaking time")

    return segments

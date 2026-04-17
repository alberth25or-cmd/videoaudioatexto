"""
merger.py
---------
Aligns Whisper transcription segments with pyannote diarization segments,
then optionally merges consecutive same-speaker segments.

Alignment strategy:
  For each Whisper segment, calculate overlap (in seconds) with every
  diarization segment and assign the speaker with the most overlap.
  This approach handles cases where a spoken phrase spans a speaker boundary.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_ts(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _assign_speaker(
    seg_start: float,
    seg_end: float,
    diar_segments: list[dict],
) -> str:
    """Return the speaker ID with the most overlap for the given time window."""
    overlap_by_speaker: dict[str, float] = {}

    for d in diar_segments:
        overlap = max(0.0, min(seg_end, d["end"]) - max(seg_start, d["start"]))
        if overlap > 0:
            speaker = d["speaker"]
            overlap_by_speaker[speaker] = overlap_by_speaker.get(speaker, 0.0) + overlap

    if not overlap_by_speaker:
        return "Unknown"

    return max(overlap_by_speaker, key=overlap_by_speaker.get)


def _normalize_speaker_names(segments: list[dict]) -> list[dict]:
    """
    Replace pyannote internal IDs (SPEAKER_00, SPEAKER_01 …)
    with friendly labels (Speaker 1, Speaker 2 …).
    'Unknown' is kept as-is.
    """
    mapping: dict[str, str] = {}
    counter = 1

    for seg in segments:
        raw = seg["speaker"]
        if raw == "Unknown" or raw in mapping:
            continue
        mapping[raw] = f"Speaker {counter}"
        counter += 1

    for seg in segments:
        if seg["speaker"] != "Unknown":
            seg["speaker"] = mapping[seg["speaker"]]

    return segments


def _merge_consecutive(
    segments: list[dict],
    gap_threshold: float,
) -> list[dict]:
    """
    Merge adjacent segments from the same speaker when the gap between
    them is <= gap_threshold seconds. Produces cleaner, longer utterances.
    """
    if not segments:
        return segments

    merged = [dict(segments[0])]

    for seg in segments[1:]:
        last = merged[-1]
        gap = seg["_start"] - last["_end"]

        if seg["speaker"] == last["speaker"] and gap <= gap_threshold:
            last["end"] = seg["end"]
            last["_end"] = seg["_end"]
            last["text"] = last["text"].rstrip() + " " + seg["text"].lstrip()
        else:
            merged.append(dict(seg))

    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def merge_segments(
    transcription: dict,
    diarization: list[dict],
    merge_gap: float = 1.5,
) -> list[dict]:
    """
    Combine Whisper transcription with pyannote diarization into the
    final segment list.

    Args:
        transcription:  Output of transcriber.transcribe().
        diarization:    Output of diarizer.diarize() (may be empty list).
        merge_gap:      Max gap in seconds to merge same-speaker segments.
                        Set to 0 to disable merging.

    Returns:
        List of dicts matching the output spec:
        [{"speaker": "Speaker 1", "start": "00:00:01", "end": "00:00:05", "text": "..."}]
    """
    result: list[dict] = []
    no_diarization = not diarization  # empty list = skip diarization

    for seg in transcription["segments"]:
        text = seg["text"].strip()
        if not text:
            continue

        speaker = (
            "Speaker 1"
            if no_diarization
            else _assign_speaker(seg["start"], seg["end"], diarization)
        )

        result.append(
            {
                "speaker": speaker,
                "start": _format_ts(seg["start"]),
                "end": _format_ts(seg["end"]),
                "_start": seg["start"],   # internal — removed before output
                "_end": seg["end"],
                "text": text,
            }
        )

    # Merge consecutive same-speaker segments
    if merge_gap > 0:
        result = _merge_consecutive(result, merge_gap)

    # Normalise speaker names (SPEAKER_00 -> Speaker 1)
    if not no_diarization:
        result = _normalize_speaker_names(result)

    # Strip internal fields
    for seg in result:
        seg.pop("_start", None)
        seg.pop("_end", None)

    return result

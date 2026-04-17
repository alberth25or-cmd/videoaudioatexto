"""
text_cleaner.py
---------------
Conservative filler-word removal for Spanish and English transcripts.

Only patterns that are almost never meaningful on their own are removed
(pure hesitation sounds like "eh", "mm", "uh", etc.).
More contextual fillers (e.g. "bueno", "pues", "like") are kept by default
and only removed in aggressive mode to avoid accidentally removing real words.
"""

from __future__ import annotations

import re


# ---------------------------------------------------------------------------
# Pattern sets
# ---------------------------------------------------------------------------

# Safe to remove in all contexts (pure hesitation sounds)
_SAFE: list[str] = [
    r"\beh+\b",
    r"\behm+\b",
    r"\buh+\b",
    r"\bum+\b",
    r"\ber+\b",
    r"\bah+\b",
    r"\bmm+\b",
    r"\bhmm+\b",
    r"\bmmm+\b",
]

# Only removed in aggressive mode — can have real meaning in context
_AGGRESSIVE_ES: list[str] = [
    r"\bo sea\b",
    r"\bdigamos\b",
    r"\ba ver\b",
    r"\bno\?\B",   # trailing "¿no?" as tag question
]

_AGGRESSIVE_EN: list[str] = [
    r"\byou know\b",
    r"\bI mean\b",
    r"\bkind of\b",
    r"\bsort of\b",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_text(
    text: str,
    language: str = "es",
    aggressive: bool = False,
) -> str:
    """
    Remove filler words from a transcription segment.

    Args:
        text:       Input text.
        language:   ISO language code ('es' or 'en'). Controls aggressive patterns.
        aggressive: Also remove contextual fillers (higher risk of false positives).

    Returns:
        Cleaned text string.
    """
    patterns = list(_SAFE)

    if aggressive:
        patterns += _AGGRESSIVE_ES if language == "es" else _AGGRESSIVE_EN

    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Collapse multiple whitespace and fix punctuation spacing
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s([,\.!?;:])", r"\1", text)

    return text


def clean_segments(
    segments: list[dict],
    language: str = "es",
    aggressive: bool = False,
) -> list[dict]:
    """
    Apply clean_text() to every segment's 'text' field in-place.

    Args:
        segments:   List of segment dicts (output of merger.merge_segments).
        language:   Language code.
        aggressive: See clean_text().

    Returns:
        Same list with text fields cleaned.
    """
    for seg in segments:
        seg["text"] = clean_text(seg["text"], language=language, aggressive=aggressive)
    return segments

"""Voice input: turn a recorded question (audio file) into text.

Uses faster-whisper (free, runs locally, supports Telugu, Hindi and Tamil).
    pip install faster-whisper
The first call downloads the model (~140 MB for 'base'; use 'small' for better accuracy).
"""

from __future__ import annotations

_model = None


def transcribe(audio_path: str, lang: str | None = None, model_size: str = "small") -> tuple[str, str]:
    """Return (text, detected_language). `lang` may be 'te', 'hi', 'ta', 'en' or None for auto."""
    global _model
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("Voice input needs faster-whisper: pip install faster-whisper") from exc
    if _model is None:
        _model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments, info = _model.transcribe(audio_path, language=lang, vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text, info.language

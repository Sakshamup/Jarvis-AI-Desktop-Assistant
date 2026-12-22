import asyncio
import os
import tempfile
import threading

import av
import numpy as np
from faster_whisper import WhisperModel
from . import diagnostics

MODEL_NAME = os.getenv("JARVIS_WHISPER", "small")
HINTS = ("Jarvis, YouTube, WhatsApp, Snapchat, GitHub, LinkedIn, Gmail, VS Code, Notepad, "
         "Bluetooth, screenshot, screen, error, code, webpage, Bhopal")
MIN_LOGPROB = float(os.getenv("JARVIS_MIN_LOGPROB", "-0.8"))   # lower than this = "not sure"
MAX_NO_SPEECH = 0.6
MAX_COMPRESSION = 2.4                                           # high = Whisper got stuck repeating
MIN_AUDIO_RMS = 0.002                                           # skip dead silence before running Whisper

_model = None
_model_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    return _model


def load():
    """Load the speech model at startup, so the first command isn't slow."""
    _get_model()


def status() -> dict:
    """Return read-only STT status without loading Whisper."""
    return {
        "engine": "faster-whisper",
        "model": MODEL_NAME,
        "loaded": _model is not None,
        "compute_type": "int8",
    }


def _decode(path: str) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float samples."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(path) as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def quality(segs):
    """(average log-probability, worst no-speech chance, worst repetition ratio) of a transcription."""
    weights = [max(s.end - s.start, 0.01) for s in segs]
    lp = sum(s.avg_logprob * w for s, w in zip(segs, weights)) / sum(weights)
    return lp, max(s.no_speech_prob for s in segs), max(s.compression_ratio for s in segs)


def is_uncertain(lp, ns, cr):
    return lp < MIN_LOGPROB or cr > MAX_COMPRESSION or (ns > MAX_NO_SPEECH and lp < -0.5)


def _transcribe(path: str) -> dict:
    audio = None
    try:
        audio = _decode(path)
        if audio.size < 1600:  # < 0.1s at 16 kHz
            return {"text": "", "uncertain": False}
        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < MIN_AUDIO_RMS:
            return {"text": "", "uncertain": False}
        segments, _ = _get_model().transcribe(
            audio, beam_size=5, vad_filter=True, language="en", initial_prompt=HINTS)
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        if not segs or not text:
            return {"text": "", "uncertain": False}
        lp, ns, cr = quality(segs)
        unsure = is_uncertain(lp, ns, cr)
        print(f"[JARVIS] speech: {text!r}  avg_logprob={lp:.2f} no_speech={ns:.2f}"
              + ("  -> NOT SURE" if unsure else ""))
        return {"text": text, "uncertain": unsure}
    except Exception as e:
        print(f"[JARVIS] STT error: {type(e).__name__}: {str(e)[:120]}")
        diagnostics.record_event("stt", "error", f"STT transcription failed: {type(e).__name__}")
        return {"text": "", "uncertain": False}
    finally:
        del audio


async def transcribe_bytes(data: bytes, suffix: str = ".webm") -> dict:
    if not data or len(data) < 44:
        return {"text": "", "uncertain": False}
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return await asyncio.to_thread(_transcribe, path)
    finally:
        if os.path.exists(path):
            os.remove(path)
import asyncio
import re

import edge_tts
from . import diagnostics

VOICE = "en-IN-NeerjaNeural"
SYNTH_TIMEOUT_S = 12.0


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#>]", "", text)
    return re.sub(r"\s+", " ", text).strip()


async def _synthesize_raw(clean_text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(clean_text, voice, rate="+5%")
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


async def synthesize(text: str, voice: str = VOICE) -> bytes:
    """Turn text into MP3 bytes using Edge TTS with a bounded timeout."""
    clean = clean_for_speech(text)
    if not clean:
        return b""
    try:
        return await asyncio.wait_for(_synthesize_raw(clean, voice), timeout=SYNTH_TIMEOUT_S)
    except Exception as e:
        print(f"[JARVIS] TTS error: {type(e).__name__}: {str(e)[:120]}")
        diagnostics.record_event("tts", "warn", f"Edge TTS unavailable: {type(e).__name__}")
        return b""


def status() -> dict:
    """Return read-only TTS configuration status."""
    return {
        "engine": "edge-tts",
        "voice": VOICE,
        "available": True,
    }
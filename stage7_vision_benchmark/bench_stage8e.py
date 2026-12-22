"""Stage 8E: Repeatable Performance & Memory Baseline/Post-Opt Benchmark."""

import asyncio
import io
import json
import os
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
from fastapi.testclient import TestClient

from backend import history, llm_remote, local_llm, screen, stt, tts
from backend.main import app
from test_local_vlm import make_ui_image


def ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def make_silent_wav_bytes(seconds: float = 0.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(int(seconds * sr), dtype=np.int16).tobytes())
    return buf.getvalue()


def main(tag: str = "before") -> None:
    history.clear()
    client = TestClient(app)
    metrics = {"tag": tag, "ram_start_mb": ram_mb()}

    # 1. Groq normal response latency (3 calls, spaced to avoid 10 RPM limit)
    groq_times = []
    for q in ("Say hello in three words.", "Name one planet.", "What is 2 plus 2 in words?"):
        t0 = time.perf_counter()
        r = llm_remote.ask(q)
        dt = round((time.perf_counter() - t0) * 1000, 1)
        if r is not None:
            groq_times.append(dt)
        time.sleep(0.5)
    metrics["groq_latencies_ms"] = groq_times
    metrics["groq_avg_ms"] = round(sum(groq_times) / len(groq_times), 1) if groq_times else None

    # 2. TTS synthesis latency
    t0 = time.perf_counter()
    try:
        audio = asyncio.run(tts.synthesize("System check complete."))
        metrics["tts_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        metrics["tts_bytes"] = len(audio)
    except Exception as e:
        metrics["tts_ms"] = None
        metrics["tts_error"] = f"{type(e).__name__}: {e}"

    # 3. STT empty/silent audio processing latency
    wav_bytes = make_silent_wav_bytes(0.4)
    t0 = time.perf_counter()
    stt_res = asyncio.run(stt.transcribe_bytes(wav_bytes, ".wav"))
    metrics["stt_silent_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    metrics["stt_silent_res"] = stt_res
    metrics["ram_after_stt_mb"] = ram_mb()

    # 4. Screen Awareness (OCR + OpenCV, Florence skipped on text-heavy UI)
    ui_img = make_ui_image()
    try:
        with patch("backend.screen.ImageGrab.grab", return_value=ui_img):
            t0 = time.perf_counter()
            scr_res = screen._analyze_sync("What error is shown in the editor?")
            metrics["screen_ocr_cv_total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            metrics["screen_ocr_ms"] = scr_res.get("ocr_ms")
            metrics["screen_cv_ms"] = scr_res.get("cv_ms")
    finally:
        ui_img.close()
    metrics["ram_after_screen_mb"] = ram_mb()

    # 5. Repeated /chat deterministic commands (10x)
    t0 = time.perf_counter()
    for _ in range(10):
        res = client.post("/chat", json={"message": "what time is it"})
        assert res.status_code == 200
    metrics["chat_10x_deterministic_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 6. Qwen init & inference
    t0 = time.perf_counter()
    local_llm.load()
    metrics["qwen_load_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    t0 = time.perf_counter()
    q_reply = local_llm._generate_chat("Say hi briefly.")
    metrics["qwen_infer_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    metrics["qwen_sample"] = q_reply[:80]
    metrics["ram_peak_mb"] = ram_mb()

    out_path = Path(f"C:/Jarvis/stage7_vision_benchmark/bench_8e_{tag}.json")
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "before")

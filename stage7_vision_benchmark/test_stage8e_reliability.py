"""Stage 8E: Comprehensive Performance, Fallback, Voice & Reliability Test Suite."""

import asyncio
import io
import json
import os
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import psutil
from fastapi.testclient import TestClient

from backend import history, llm_remote, local_llm, screen, stt, tts, wake
from backend.main import app
from test_local_vlm import make_ui_image


def ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def make_wav_bytes(seconds: float = 0.4, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(int(seconds * sr), dtype=np.int16).tobytes())
    return buf.getvalue()


def reset_groq_state():
    llm_remote._cooldown_until = 0.0
    llm_remote._fails = 0
    llm_remote._last_error_kind = None


def main() -> None:
    history.clear()
    client = TestClient(app)
    out = {"ram_start_mb": ram_mb(), "tests": {}}

    # 1. Groq normal response (mocked client for deterministic unit verification)
    reset_groq_state()
    mock_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hello there!", tool_calls=None))]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_resp
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), \
         patch("backend.llm_remote._get_client", return_value=mock_client):
        r1 = llm_remote.ask("Hi Jarvis")
        assert r1 == {"reply": "Hello there!"}, f"Unexpected: {r1}"
    out["tests"]["1_groq_normal"] = "PASSED"

    # 2. Groq timeout
    class APITimeoutError(Exception):
        pass
    reset_groq_state()
    mock_client.chat.completions.create.side_effect = APITimeoutError("timed out")
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), \
         patch("backend.llm_remote._get_client", return_value=mock_client):
        r2 = llm_remote.ask("Hi")
        assert r2 is None and llm_remote._last_error_kind == "timeout"
    out["tests"]["2_groq_timeout"] = "PASSED"

    # 3. Groq HTTP 429 with Retry-After header
    class RateLimitError(Exception):
        def __init__(self, msg, headers):
            super().__init__(msg)
            self.response = SimpleNamespace(headers=headers)
    reset_groq_state()
    mock_client.chat.completions.create.side_effect = RateLimitError("429", {"retry-after": "15"})
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), \
         patch("backend.llm_remote._get_client", return_value=mock_client):
        t_before = time.time()
        r3 = llm_remote.ask("Hi")
        assert r3 is None and llm_remote._last_error_kind == "rate_limit"
        assert 10.0 <= (llm_remote._cooldown_until - t_before) <= 20.0
        assert llm_remote.available() is False
    out["tests"]["3_groq_429_retry_after"] = "PASSED"

    # 4. Groq network failure
    class APIConnectionError(Exception):
        pass
    reset_groq_state()
    mock_client.chat.completions.create.side_effect = APIConnectionError("DNS failed")
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), \
         patch("backend.llm_remote._get_client", return_value=mock_client):
        r4 = llm_remote.ask("Hi")
        assert r4 is None and llm_remote._last_error_kind == "connection"
    out["tests"]["4_groq_network_failure"] = "PASSED"

    # 5. Groq invalid / empty response
    reset_groq_state()
    mock_client.chat.completions.create.side_effect = None
    mock_client.chat.completions.create.return_value = SimpleNamespace(choices=[])
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), \
         patch("backend.llm_remote._get_client", return_value=mock_client):
        r5 = llm_remote.ask("Hi")
        assert r5 is None
    out["tests"]["5_groq_invalid_response"] = "PASSED"

    # 6. Qwen fallback
    with patch("backend.llm_remote.available", return_value=False), \
         patch("backend.local_llm._generate_chat", return_value="Qwen fallback reply."):
        r6 = client.post("/chat", json={"message": "Explain recursion simply."})
        assert r6.status_code == 200 and r6.json()["reply"] == "Qwen fallback reply."
    out["tests"]["6_qwen_fallback"] = "PASSED"

    # 7. Qwen initialization failure (cooldown prevents retry storm)
    orig_model, orig_tok = local_llm._model, local_llm._tok
    local_llm._model = None
    local_llm._tok = None
    local_llm._load_retry_after = 0.0
    try:
        with patch("backend.local_llm.AutoTokenizer.from_pretrained", side_effect=OSError("disk error")):
            assert local_llm.load() is None
            assert local_llm._load_retry_after > time.time()
    finally:
        local_llm._model, local_llm._tok = orig_model, orig_tok
        local_llm._load_retry_after = 0.0
    out["tests"]["7_qwen_init_failure"] = "PASSED"

    # 8. Both providers unavailable -> friendly response, no crash
    with patch("backend.llm_remote.available", return_value=False), \
         patch("backend.local_llm._generate_chat", return_value=""):
        r8 = client.post("/chat", json={"message": "Tell me about quantum computing."})
        assert r8.status_code == 200 and "trouble reaching" in r8.json()["reply"].lower()
    out["tests"]["8_both_providers_unavailable"] = "PASSED"

    # 9. Concurrent requests (safe serialization & no crash)
    con_replies = []
    def worker(i):
        resp = client.post("/chat", json={"message": "what time is it"})
        con_replies.append((resp.status_code, resp.json().get("reply")))
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(con_replies) == 4 and all(c[0] == 200 for c in con_replies)
    out["tests"]["9_concurrent_requests"] = "PASSED"

    # 10 & 11. Repeated requests, memory stability, and model reuse
    ram_a = ram_mb()
    for _ in range(15):
        assert client.post("/chat", json={"message": "what is the date"}).status_code == 200
    ram_b = ram_mb()
    assert (ram_b - ram_a) < 50.0
    out["tests"]["10_11_repeated_stability_reuse"] = f"PASSED (delta={round(ram_b - ram_a, 1)}MB)"

    # 12. Empty speech input (silence rejected fast without crash)
    r12 = asyncio.run(stt.transcribe_bytes(make_wav_bytes(0.4), ".wav"))
    assert r12 == {"text": "", "uncertain": False}
    out["tests"]["12_empty_speech_input"] = "PASSED"

    # 13. Speech-recognition failure -> graceful empty response, no 500
    with patch("backend.stt._decode", side_effect=RuntimeError("corrupt audio")):
        r13 = client.post("/stt", files={"audio": ("bad.webm", b"x" * 100, "audio/webm")})
        assert r13.status_code == 200 and r13.json()["text"] == ""
    out["tests"]["13_stt_failure_graceful"] = "PASSED"

    # 14. TTS failure -> clean 503 so frontend falls back to browser voice
    with patch("backend.tts._synthesize_raw", side_effect=RuntimeError("network down")):
        r14 = client.post("/tts", json={"text": "Hello"})
        assert r14.status_code == 503
    out["tests"]["14_tts_failure_graceful"] = "PASSED"

    # 15 & 16. Interruption during speech & wake-word state transitions
    js = Path("C:/Jarvis/frontend/app.js").read_text(encoding="utf-8")
    assert "ttsAbort" in js and "u.onerror = () => afterSpeech()" in js and "screenPolling" in js
    wake.pause(); assert wake.status()["paused"] is True
    wake.resume(); assert wake.status()["paused"] is False
    wake.pause()
    out["tests"]["15_16_interruption_and_wake_states"] = "PASSED"

    # 17 & 18. Screen Awareness & follow-up regression
    with patch("backend.screen.ImageGrab.grab", return_value=make_ui_image()), \
         patch("backend.llm_remote.chat_completion", return_value=(
             SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="SyntaxError on line 2."))]), None
         )):
        r17 = client.post("/chat", json={"message": "Hey Jarvis, what error is on my screen?"})
        assert r17.status_code == 200 and "SyntaxError" in r17.json()["reply"]
    with patch("backend.screen.ImageGrab.grab", side_effect=AssertionError("No recapture on follow-up")), \
         patch("backend.llm_remote.chat_completion", return_value=(
             SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Missing closing parenthesis."))]), None
         )):
        r18 = client.post("/chat", json={"message": "Explain this further."})
        assert r18.status_code == 200 and "parenthesis" in r18.json()["reply"]
    out["tests"]["17_18_screen_and_followup_regression"] = "PASSED"

    # 19 & 20. Conversation context & permission/desktop-action regression
    r19 = client.post("/chat", json={"message": "shut down the computer"})
    assert "Are you sure" in r19.json()["reply"]
    with patch("backend.mcp_client.call_tool", side_effect=AssertionError("Must not execute!")):
        r20 = client.post("/chat", json={"message": "no"})
        assert "won't" in r20.json()["reply"].lower()
    tok = client.post("/screen/request").json()["token"]
    client.post("/screen/deny", json={"token": tok})
    assert client.post("/screen/analyze", json={"token": tok, "approved": True, "question": "test"}).status_code == 403
    out["tests"]["19_20_context_and_permission_regression"] = "PASSED"

    history.clear()
    reset_groq_state()
    out["ram_end_mb"] = ram_mb()
    Path("C:/Jarvis/stage7_vision_benchmark/results_stage8e.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"All 20 Stage 8E checks PASSED | RAM: {out['ram_start_mb']} -> {out['ram_end_mb']} MB")


if __name__ == "__main__":
    main()

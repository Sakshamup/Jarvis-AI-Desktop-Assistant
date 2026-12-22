import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi import Response
from .tts import synthesize
from . import diagnostics, llm_remote, local_llm, mcp_client, screen, stt as stt_mod, tts as tts_mod, wake

from .agent import run_agent
from .local_llm import load
from .stt import transcribe_bytes


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only preload Qwen (~2.5 GB RAM) at startup if Groq is unconfigured or explicitly requested
    if not llm_remote.available() or os.getenv("JARVIS_PRELOAD_LOCAL") == "1":
        await asyncio.to_thread(load)
        print("[JARVIS] local model ready")
    else:
        print("[JARVIS] Groq active; local Qwen set to lazy fallback")
    await mcp_client.start()        # start the desktop MCP server
    wake.start()                    # start listening for "Hey Jarvis"
    yield
    wake.stop()
    await mcp_client.stop()


app = FastAPI(title="Jarvis", lifespan=lifespan)

class ChatIn(BaseModel):
    message: str
    uncertain: bool = False


@app.post("/chat")
async def chat(body: ChatIn):
    return {"reply": await run_agent(body.message, body.uncertain)}


@app.post("/stt")
async def stt(audio: UploadFile = File(...)):
    data = await audio.read()
    suffix = os.path.splitext(audio.filename or "")[1] or ".webm"
    return await transcribe_bytes(data, suffix)       # {"text": ..., "uncertain": ...}

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND.exists():
    class TTSIn(BaseModel):
        text: str


@app.post("/tts")
async def tts(body: TTSIn):
    audio = await synthesize(body.text)
    if not audio:
        raise HTTPException(status_code=503, detail="TTS unavailable")
    return Response(content=audio, media_type="audio/mpeg")

@app.get("/wake/status")
async def wake_status():
    return wake.status()


@app.post("/wake/pause")
async def wake_pause():
    wake.pause()
    return wake.status()


@app.post("/wake/resume")
async def wake_resume():
    wake.resume()
    return wake.status()


class ScreenAnalyzeIn(BaseModel):
    token: str
    approved: bool = False
    question: str = "Summarize what is currently on my screen."


class ScreenDenyIn(BaseModel):
    token: str = ""


@app.get("/screen/status")
async def screen_status():
    return {"active": screen.is_active()}


@app.get("/system/status")
async def system_status():
    """Read-only system health, provider readiness, resources, and diagnostics."""
    groq_st = llm_remote.status()
    qwen_st = local_llm.status()
    if groq_st["available"]:
        active_provider = f"Groq ({groq_st['model']})"
        fallback_state = "Standby (Qwen loaded)" if qwen_st["loaded"] else "Standby (Qwen lazy)"
    elif qwen_st["loaded"]:
        active_provider = f"Local ({qwen_st['model']})"
        fallback_state = "Active (Groq unavailable)"
    elif qwen_st["retry_cooldown_seconds"] > 0:
        active_provider = "Unavailable"
        fallback_state = f"Load retry cooldown ({qwen_st['retry_cooldown_seconds']}s)"
    else:
        active_provider = f"Local lazy ({qwen_st['model']})"
        fallback_state = "Ready on demand (Groq unavailable)"

    return {
        "core": {
            "backend": "online",
            "uptime_seconds": diagnostics.uptime_seconds(),
        },
        "ai": {
            "groq": groq_st,
            "qwen": qwen_st,
            "active_provider": active_provider,
            "fallback_status": fallback_state,
        },
        "voice": {
            "wake": wake.status(),
            "stt": stt_mod.status(),
            "tts": tts_mod.status(),
        },
        "screen": screen.status(),
        "mcp": mcp_client.status(),
        "resources": diagnostics.get_resources(),
        "diagnostics": diagnostics.get_events(),
    }


@app.post("/screen/request")
async def screen_request():
    token = screen.create_permission_token()
    return {
        "token": token,
        "message": (
            "Jarvis will inspect your currently visible primary screen in memory. "
            "No screenshot will be saved to disk, and only extracted text will be "
            "sent to the AI. Do you allow this one-time screen capture?"
        ),
    }


@app.post("/screen/deny")
async def screen_deny(body: ScreenDenyIn):
    screen.deny_permission_token(body.token)
    return {"denied": True}


@app.post("/screen/analyze")
async def screen_analyze(body: ScreenAnalyzeIn):
    if not body.approved or not screen.consume_permission_token(body.token):
        raise HTTPException(
            status_code=403,
            detail="Explicit one-time permission is required for every screen capture.",
        )
    question = body.question.strip() or "Summarize what is currently on my screen."
    try:
        return await screen.analyze_screen(question)
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "reply": "Sorry, screen analysis failed before completing.",
        }

app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
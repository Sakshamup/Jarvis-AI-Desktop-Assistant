import json
import os
import re
import threading
import time
from datetime import datetime
from dotenv import load_dotenv
from .tools.info import DEFAULT_CITY
from . import diagnostics

load_dotenv()

BASE_URL = "https://api.groq.com/openai/v1"
TIMEOUT = 8                       # seconds to wait before falling back to the local brain

_client = None
_client_lock = threading.Lock()
_state_lock = threading.Lock()
_cooldown_until = 0.0
_fails = 0
_last_error_kind = None

TOOLS = [{
    "type": "function",
    "function": {
        "name": "execute",
        "description": "Carry out ONE command on the user's PC, in one of the allowed forms.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string",
                                       "description": "One short command, e.g. 'open whatsapp'."}},
            "required": ["command"],
        },
    },
}]


def _system(topic_hint: str = ""):
    today = datetime.now().strftime("%A, %d %B %Y")
    hint_line = f"\nRecent conversation topics (use only if the user resumes an earlier topic): {topic_hint}" if topic_hint else ""
    return f"""You are Jarvis, a natural, helpful voice assistant running on the user's Windows PC. Today is {today}. The user lives in {DEFAULT_CITY}, India.{hint_line}

If the user wants you to DO something on the PC, call the execute tool with ONE command, written in exactly one of these forms (use the user's own names for apps, songs and places):
- open <app, website or folder>   e.g. open whatsapp, open github, open downloads
- close <app> / switch to <app> / minimize <app> / maximize <app>
- play <song or video>   e.g. play the song believer by imagine dragons / play python tutorial third video
- pause the video / resume / next video / previous video / skip <n> seconds / go back <n> seconds
- search google for <topic> / search amazon for <thing>   (also flipkart, github, wikipedia)
- directions to <place> / where is <place> / <thing> near me
- what's the weather / weather in <city> / what time is it / what's the date / what's my battery
- volume up / volume down / mute / brightness up / brightness down / set brightness to <n> percent
- turn on bluetooth / turn off bluetooth / take a screenshot
- look at my screen and answer: <question>   (ONLY when the user explicitly asks about what is currently visible on their screen, e.g. "what is written on my screen", "explain this error", "summarize this webpage")
- shut down the computer / restart the computer
- tell me a joke / tell me a fun fact
- maths: what is 15 percent of 2400 / convert 5 kilometres to miles

Conversation & reasoning rules:
- Speak naturally like a capable human assistant, plain text only (no markdown, no asterisks, no bullet lists).
- Avoid robotic or repetitive filler like "Certainly! I would be happy to assist you with that." Vary natural openings ("Sure.", "Got it.", "Let's do that.", or answer directly).
- Keep simple answers short (1-2 sentences); give clear, practical detail (2-4 spoken sentences) when the user asks for an explanation, recommendation, or technical plan.
- Maintain topic continuity across turns. Resolve pronouns and references ("that", "the second option", "make it simpler", "do the same for Java") using recent turns.
- If the user briefly switches topics (e.g. asks the weather) and then returns ("let's continue the website"), seamlessly resume the earlier topic.
- Handle corrections by updating only what the user changed while keeping prior constraints (e.g. "Actually, I meant Java" keeps "beginner" level).
- Match the user's language naturally: if the user uses English, reply in English; if the user uses Hinglish (Romanized Hindi+English), reply in Romanized Hinglish (do not switch to Devanagari script).
- Never guess missing details for PC actions: if an app or place is unclear, ask one short question instead of calling execute.
- Questions about current weather, time, date, battery, arithmetic, or unit conversion are requests to DO: use execute."""

def _tidy(text):
    """Make a reply safe to show and to speak: no markdown, no odd characters."""
    text = re.sub(r"[*_`#>]+", "", text)
    for a, b in (("\u202f", " "), ("\u00a0", " "), ("\u2011", "-"), ("\u2013", ", "),
                 ("\u2014", ", "), ("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(a, b)
    return " ".join(text.split())

def available():
    return bool(os.getenv("GROQ_API_KEY")) and time.time() >= _cooldown_until


def _get_client():
    """Return a shared, thread-safe OpenAI/Groq client with HTTP keep-alive."""
    global _client
    with _client_lock:
        if _client is None:
            from openai import OpenAI
            _client = OpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url=BASE_URL,
                timeout=TIMEOUT,
                max_retries=0,
            )
        return _client


def _retry_after_seconds(exc, default_s: float) -> float:
    """Extract Retry-After seconds from an HTTP 429 response if provided."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw:
        try:
            return max(5.0, min(float(raw), 3600.0))
        except ValueError:
            pass
    msg = str(exc).lower()
    if "requests per day" in msg or "tokens per day" in msg:
        return 1800.0  # daily quota exhausted: avoid hammering for 30 min
    return default_s


def _record_error(e: Exception) -> tuple[str, str]:
    """Classify provider failure and update circuit-breaker cooldown without leaking keys."""
    global _cooldown_until, _fails, _last_error_kind
    name, now = type(e).__name__, time.time()
    with _state_lock:
        if name == "AuthenticationError":
            _cooldown_until, _last_error_kind = now + 3600, "auth"
            why = "the key was rejected, check GROQ_API_KEY in .env"
        elif name == "RateLimitError":
            wait_s = _retry_after_seconds(e, 60.0)
            _cooldown_until, _last_error_kind = now + wait_s, "rate_limit"
            why = f"rate limit reached, pausing for {int(wait_s)}s"
        elif name == "NotFoundError":
            _cooldown_until, _last_error_kind = now + 600, "not_found"
            why = "model not found, check JARVIS_GROQ_MODEL"
        elif name in ("APITimeoutError", "TimeoutError"):
            _fails += 1
            _last_error_kind = "timeout"
            if _fails >= 3:
                _cooldown_until = now + 90
            why = "request timed out"
        elif name == "APIConnectionError":
            _fails += 1
            _last_error_kind = "connection"
            if _fails >= 3:
                _cooldown_until = now + 90
            why = "network connection failed"
        else:
            _fails += 1
            _last_error_kind = name
            if _fails >= 3:
                _cooldown_until = now + 120
            why = name
    print(f"[JARVIS] hosted model unavailable: {why} ({str(e)[:120]})")
    diagnostics.record_event("groq", "warn" if _last_error_kind == "rate_limit" else "error", f"Groq unavailable: {why}")
    return _last_error_kind or name, why


def status() -> dict:
    """Return read-only Groq provider status without making any network calls."""
    configured = bool(os.getenv("GROQ_API_KEY"))
    now = time.time()
    with _state_lock:
        cd = max(0, int(_cooldown_until - now))
        fails = _fails
        last_err = _last_error_kind
    return {
        "configured": configured,
        "available": configured and cd == 0,
        "cooldown_seconds": cd,
        "consecutive_failures": fails,
        "last_error": last_err,
        "model": os.getenv("JARVIS_GROQ_MODEL", "openai/gpt-oss-120b"),
    }


def chat_completion(messages, max_tokens: int = 500, temperature: float = 0.2, tools=None):
    """Shared Groq chat-completions call with keep-alive client and error classification."""
    global _fails, _last_error_kind
    if not available():
        return None, "Groq unavailable or in cooldown."
    try:
        client = _get_client()
        model = os.getenv("JARVIS_GROQ_MODEL", "openai/gpt-oss-120b")

        def call(**extra):
            kw = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **extra,
            }
            if tools is not None:
                kw["tools"] = tools
                kw["tool_choice"] = "auto"
            return client.chat.completions.create(**kw)

        try:
            r = call(extra_body={"reasoning_effort": "low"})
        except Exception as e:
            if type(e).__name__ == "BadRequestError" and "reasoning" in str(e).lower():
                r = call()
            else:
                raise
        with _state_lock:
            _fails = 0
            _last_error_kind = None
        return r, None
    except Exception as e:
        _, why = _record_error(e)
        return None, why


def ask(user_text, past=None, topic_hint: str = ""):
    """{'command': ...} or {'reply': ...}, or None if the hosted model can't be used right now."""
    if not available():
        return None
    messages = [{"role": "system", "content": _system(topic_hint)}]
    messages += list(past or [])[-8:]
    messages.append({"role": "user", "content": user_text})
    r, _ = chat_completion(messages, max_tokens=800, temperature=0.2, tools=TOOLS)
    if r is None or not getattr(r, "choices", None):
        return None
    msg = r.choices[0].message
    if msg.tool_calls:
        try:
            args = json.loads(msg.tool_calls[0].function.arguments or "{}")
            cmd = str(args.get("command", "")).strip()
            if cmd:
                return {"command": cmd}
        except (ValueError, TypeError):
            pass
    text = (msg.content or "").strip()
    return {"reply": _tidy(text)} if text else None
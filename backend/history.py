import json
import re
import time
from collections import deque

MAX_TURNS = 4            # exchanges the model gets to see
TTL = 600                # forget after 10 minutes of silence
SCREEN_TTL = 300         # retain text-only screen context for 5 minutes
MAX_SCREEN_CHARS = 6000  # bounded text-only screen summary
MODEL_TOOLS = {"play_youtube_video", "open_youtube"}   # tools the small model knows about

_turns = deque(maxlen=12)
_screen_ctx = None
_topics = deque(maxlen=3)   # bounded recent non-utility topics for topic switching


def set_screen_context(question: str, context_text: str, reply: str):
    """Store bounded, text-only screen analysis context for follow-up questions."""
    global _screen_ctx
    _screen_ctx = {
        "question": str(question)[:300],
        "context": str(context_text)[:MAX_SCREEN_CHARS],
        "reply": str(reply)[:1000],
        "at": time.time(),
    }


def get_screen_context():
    """Return active text-only screen context if unexpired, else None."""
    global _screen_ctx
    if _screen_ctx is None:
        return None
    if time.time() - _screen_ctx["at"] >= SCREEN_TTL:
        _screen_ctx = None
        return None
    return dict(_screen_ctx)


def clear_screen_context():
    global _screen_ctx
    _screen_ctx = None


_UTILITY_TOOLS = {
    "get_time", "get_date", "get_weather", "volume", "brightness", "bluetooth",
    "battery_status", "lock_screen", "take_screenshot", "open_settings",
    "tell_joke", "tell_fact", "calculate", "convert_units",
}


def add(user_text, decision, reply):
    now = time.time()
    _turns.append({"user": user_text, "decision": decision, "reply": reply, "at": now})
    tool = (decision or {}).get("tool", "none")
    if tool == "none" and len(user_text.split()) >= 3:
        entry = f"User: {user_text[:100]} -> Jarvis: {str(reply)[:120]}"
        if not _topics or _topics[-1]["text"] != entry:
            _topics.append({"text": entry, "at": now})


def topic_summary() -> str:
    """Return a brief summary of recent conversational topics (excluding expired ones)."""
    now = time.time()
    fresh = [t["text"] for t in _topics if now - t["at"] < TTL]
    return " | ".join(fresh)


def clear():
    _turns.clear()
    _topics.clear()
    clear_screen_context()


def _fresh():
    now = time.time()
    return [t for t in _turns if now - t["at"] < TTL]


def messages():
    """Recent turns as chat messages, in the JSON format the small model answers in."""
    out = []
    for t in _fresh()[-MAX_TURNS:]:
        d = t["decision"]
        if d.get("tool") in MODEL_TOOLS:
            a = {"tool": d["tool"], "args": d.get("args", {})}
        else:                                   # everything else is shown as a plain reply
            a = {"tool": "none", "reply": str(t["reply"])[:160]}
        out.append({"role": "user", "content": t["user"]})
        out.append({"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})
    return out


_FORGET = re.compile(r"forget (?:that|this|it|everything|what i said)|start over|new topic|"
                     r"clear (?:the )?(?:history|memory|conversation|chat|screen context|screen memory)|"
                     r"reset (?:the )?conversation")


def is_forget(text):
    t = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
    return len(t.split()) <= 6 and bool(_FORGET.search(t))

def plain_messages():
    """Recent turns as ordinary chat messages (for the hosted model)."""
    out = []
    for t in _fresh()[-MAX_TURNS:]:
        out.append({"role": "user", "content": t["user"]})
        out.append({"role": "assistant", "content": str(t["reply"])[:200]})
    return out
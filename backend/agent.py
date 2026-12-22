import asyncio
import time
import weakref

from . import history, mcp_client, screen
from .local_llm import _screen_followup, decide, is_clear, is_no, is_yes
from .tools import ALL_TOOLS

TOOLS = {t.name: t for t in ALL_TOOLS}
_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_lock() -> asyncio.Lock:
    """Return an asyncio.Lock bound to the active event loop."""
    loop = asyncio.get_running_loop()
    lock = _locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _locks[loop] = lock
    return lock

CONFIRM_SECONDS = 30
MAX_REPEATS = 3          # after this many "say that again?" in a row, suggest typing
_pending = None          # shutdown / restart confirmation
_pending_intent = None   # "Did you mean ...?" confirmation
_pending_screen = None   # ambiguous screen-capture confirmation
_repeats = 0


async def _run_screen_qa(question: str) -> str:
    """Issue a single-use token and run read-only in-memory screen Q&A."""
    token = screen.create_permission_token()
    res = await screen.analyze_screen_with_token(token, question, past=history.plain_messages())
    return res.get("reply") or "I couldn't analyze your screen."


async def _run_screen_followup(question: str) -> str:
    """Answer a follow-up from retained text-only screen context without capturing."""
    res = await screen.answer_followup(question, past=history.plain_messages())
    return res.get("reply") or "I couldn't answer that follow-up."


async def _execute(decision):
    """Run one decision and return what Jarvis should say."""
    global _pending, _pending_intent, _pending_screen
    name = decision["tool"]
    if name == "none":
        return decision["reply"]
    if name == "confirm_intent":
        _pending_intent = {"command": decision["args"]["command"],
                           "until": time.time() + CONFIRM_SECONDS}
        return decision["args"]["question"]
    if name == "confirm_screen":
        if history.get_screen_context() is not None:
            return await _run_screen_followup(decision["args"]["question"])
        _pending_screen = {"question": decision["args"]["question"],
                           "until": time.time() + CONFIRM_SECONDS}
        return "Do you want me to look at your screen to answer that? Say yes or no."
    if name == "cancel_screen":
        _pending_screen = None
        return "Screen analysis cancelled."
    if name == "screen_qa":
        return await _run_screen_qa(decision["args"].get("question", "Summarize what is on my screen."))
    if name == "request_power":
        action = decision["args"]["action"]
        _pending = {"action": action, "until": time.time() + CONFIRM_SECONDS}
        label = "shut down" if action == "shutdown" else "restart"
        return f"Are you sure you want to {label} the PC? Say yes to confirm."
    if name in TOOLS:
        return await TOOLS[name].ainvoke(decision["args"])
    if mcp_client.has_tool(name):
        return await mcp_client.call_tool(name, decision["args"])
    return "Sorry, I don't know how to do that yet."


async def run_agent(user_text: str, uncertain: bool = False) -> str:
    global _pending, _pending_intent, _pending_screen, _repeats
    async with _get_lock():
        try:
            pending, _pending = _pending, None
            p_int, _pending_intent = _pending_intent, None
            p_scr, _pending_screen = _pending_screen, None
            live_pending = bool(pending and time.time() < pending["until"])
            live_intent = bool(p_int and time.time() < p_int["until"])
            live_screen = bool(p_scr and time.time() < p_scr["until"])
            yes, no = is_yes(user_text), is_no(user_text)

            if uncertain and (live_pending or live_intent or live_screen):
                _pending, _pending_intent, _pending_screen = pending, p_int, p_scr
                return "Sorry, I didn't catch that. Please say yes or no."

            if live_pending:
                if yes:
                    reply = await mcp_client.call_tool("power_action", {"action": pending["action"]})
                    history.add(user_text, {"tool": "none"}, reply)
                    return reply
                if no or "stop" in user_text.lower():
                    return "Okay, I won't."

            if live_screen:
                if yes:
                    reply = await _run_screen_qa(p_scr["question"])
                    history.add(user_text, {"tool": "screen_qa"}, reply)
                    return reply
                if no or "cancel" in user_text.lower() or "stop" in user_text.lower():
                    return "Okay, I won't look at your screen."

            heard = user_text
            if live_intent:
                if yes:
                    heard = p_int["command"]                    # "yes" to "Did you mean ...?"
                elif no or "stop" in user_text.lower():
                    return "Okay."

            if history.is_forget(heard):
                history.clear()
                return "Okay, let's start fresh."

            if history.get_screen_context() is not None and _screen_followup(heard):
                reply = await _run_screen_followup(heard)
                history.add(user_text, {"tool": "screen_followup"}, reply)
                return reply

            if uncertain and not is_clear(heard):               # Whisper unsure AND not a clear command
                _repeats += 1
                if _repeats >= MAX_REPEATS:
                    _repeats = 0
                    return ("I'm having trouble hearing you. Try moving closer to the microphone, "
                            "or type the command.")
                return "Sorry, I didn't catch that. Could you say it again?"
            _repeats = 0

            decision = await decide(heard, history.messages())
            print(f"[JARVIS] heard={user_text!r} understood={heard!r} decision={decision}")
            reply = await _execute(decision)
            history.add(user_text, decision, reply)
            return reply
        except Exception as e:
            print(f"[JARVIS] error: {type(e).__name__}: {e}")
            return f"Sorry, something failed: {type(e).__name__}"
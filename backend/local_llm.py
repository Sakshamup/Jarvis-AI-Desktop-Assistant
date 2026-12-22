import asyncio
import json
import re
import threading
import copy
import os
from transformers import DynamicCache
from .tools.chat import route as chat_route
from .tools.mathtools import _TEMPS, _UNITS, _norm_unit
from datetime import datetime
from .tools.info import DEFAULT_CITY as HOME_CITY
from pathlib import Path
from . import slots
from . import history as hist, llm_remote, diagnostics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .tools.web import resolve_site
from .appcatalog import resolve_app

MODEL_ID = os.getenv("JARVIS_LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

import time
_tok = None
_model = None
_load_lock = threading.Lock()
_load_retry_after = 0.0
_gen_lock = threading.Lock()
_prefix_msgs = None
_prefix_text = None
_prefix_ids = None
_prefix_cache = None

SYSTEM = """You are Jarvis, a voice assistant. Reply with ONE line of JSON and nothing else.

Tools:
- play_youtube_video: search YouTube and play the Nth regular video. args: query (topic only), position (1 = first, 2 = second, 3 = third...). Use an empty query when the user refers to the previous search ("play the second one").
- open_youtube: open the YouTube homepage without playing anything. args: none.

Formats:
{"tool": "play_youtube_video", "args": {"query": "...", "position": 1}}
{"tool": "open_youtube", "args": {}}
{"tool": "none", "reply": "a short friendly answer, one or two sentences"}

Use "none" for greetings, questions and chat."""

EXAMPLES = [
    ("open youtube", '{"tool": "open_youtube", "args": {}}'),
    ("open youtube and play believer",
     '{"tool": "play_youtube_video", "args": {"query": "believer", "position": 1}}'),
    ("play python tutorial third video",
     '{"tool": "play_youtube_video", "args": {"query": "python tutorial", "position": 3}}'),
    ("play the second one",
     '{"tool": "play_youtube_video", "args": {"query": "", "position": 2}}'),
    ("hello, how are you",
     '{"tool": "none", "reply": "I am doing great, thanks for asking! What can I do for you?"}'),
]


def is_loaded() -> bool:
    return _model is not None and _tok is not None


def status() -> dict:
    """Return read-only local Qwen status without triggering model load."""
    now = time.time()
    return {
        "model": MODEL_ID,
        "loaded": is_loaded(),
        "retry_cooldown_seconds": max(0, int(_load_retry_after - now)),
    }


def load():
    """Thread-safe lazy loader with failure cooldown so outages don't retry-loop."""
    global _tok, _model, _prefix_msgs, _prefix_text, _prefix_ids, _prefix_cache, _load_retry_after
    if _model is not None:
        return _model
    with _load_lock:
        if _model is not None:
            return _model
        if time.time() < _load_retry_after:
            return None
        try:
            _tok = AutoTokenizer.from_pretrained(MODEL_ID)
            dtype = torch.float32 if "0.5B" in MODEL_ID else torch.bfloat16
            _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
            _model.eval()

            _prefix_msgs = [{"role": "system", "content": SYSTEM}]
            for q, a in EXAMPLES:
                _prefix_msgs += [{"role": "user", "content": q},
                                 {"role": "assistant", "content": a}]
            _prefix_text = _tok.apply_chat_template(
                _prefix_msgs, tokenize=False, add_generation_prompt=False)
            _prefix_ids = _tok(_prefix_text, return_tensors="pt").input_ids
            _prefix_cache = DynamicCache()
            with torch.inference_mode():
                _model(input_ids=_prefix_ids, past_key_values=_prefix_cache, use_cache=True)
            diagnostics.record_event("qwen", "info", f"Local model loaded ({MODEL_ID})")
            return _model
        except Exception as e:
            _model = None
            _tok = None
            _load_retry_after = time.time() + 30.0
            print(f"[JARVIS] local model load failed ({type(e).__name__}: {str(e)[:120]})")
            diagnostics.record_event("qwen", "error", f"Local model load failed: {type(e).__name__}")
            return None


def _generate(tail_messages, max_new_tokens=120) -> str:
    if load() is None:
        return ""
    text = _tok.apply_chat_template(
        _prefix_msgs + tail_messages, tokenize=False, add_generation_prompt=True)
    inputs = _tok(text, return_tensors="pt")
    n = _prefix_ids.shape[1]

    kwargs = {}
    if text.startswith(_prefix_text) and torch.equal(inputs.input_ids[0, :n], _prefix_ids[0]):
        kwargs["past_key_values"] = copy.deepcopy(_prefix_cache)  # reuse the pre-read prompt

    with _gen_lock, torch.inference_mode():
        out = _model.generate(**inputs, max_new_tokens=max_new_tokens,
                              do_sample=False, **kwargs)
    return _tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

def _generate_chat(user_text: str, plain_history=None, topic_hint: str = "", max_new_tokens=140) -> str:
    """Natural conversational fallback on local Qwen2.5-1.5B when Groq is unavailable."""
    if load() is None:
        return ""
    today = datetime.now().strftime("%A, %d %B %Y")
    hint = f" Recent topics: {topic_hint}." if topic_hint else ""
    sys_msg = (
        f"You are Jarvis, a natural, helpful voice assistant. Today is {today}. "
        f"The user lives in {HOME_CITY}, India.{hint} "
        "Keep answers conversational, concise, and in plain text (no markdown). "
        "Maintain topic continuity, resolve references from recent turns, handle corrections "
        "by updating only what changed, and match English or Hinglish naturally."
    )
    msgs = [{"role": "system", "content": sys_msg}]
    msgs += list(plain_history or [])[-8:]
    msgs.append({"role": "user", "content": user_text})
    text = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = _tok(text, return_tensors="pt")
    with _gen_lock, torch.inference_mode():
        out = _model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return _tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def _parse(raw: str) -> dict:
    """Pull the first JSON object out of the reply; fall back to plain chat."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            tool = data.get("tool")
            if tool == "play_youtube_video":
                args = data.get("args") or {}
                try:
                    position = max(int(args.get("position", 1)), 1)
                except (TypeError, ValueError):
                    position = 1
                return {"tool": tool, "args": {
                    "query": str(args.get("query", "")).strip(),
                    "position": position,
                }}
            if tool == "open_youtube":
                return {"tool": tool, "args": {}}
            if tool == "none" and data.get("reply"):
                return {"tool": "none", "reply": str(data["reply"])}
        except json.JSONDecodeError:
            pass

    # new: the reply was cut off before the closing brace
    m2 = re.search(r'"reply"\s*:\s*"(.*)', raw, re.DOTALL)
    if m2:
        text = m2.group(1).rstrip('"} \n')
        if text:
            return {"tool": "none", "reply": text}
    # new: never read raw JSON aloud
    if raw.lstrip().startswith("{"):
        return {"tool": "none", "reply": "Sorry, I didn't get that."}
    return {"tool": "none", "reply": raw or "Sorry, I didn't get that."}

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
            "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_ORD_WORDS = "|".join(ORDINALS)
SONG_HINT = re.compile(r"\b(songs?|music|official|lyrics?|track)\b|\bby\b", re.I)
_LEAD = re.compile(
    r"^\s*(?:(?:hey\s+|ok\s+)?jarvis\s*)?(?:(?:please|can you|could you)\s+)*"
    r"(?:(?:open|launch|start)\s+youtube\s*(?:and\s+)?)?"
    r"(?:(?:play|search(?:\s+for)?|find|put\s+on)\s+)?"
    r"(?:(?:the|a)\s+)?(?:(?:songs?|videos?|music|track)\s+)?",
    re.I,
)


def _find_position(text):
    t = text.lower()
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", t)           # 3rd, 5th
    if m:
        return int(m.group(1))
    m = re.search(rf"\b({_ORD_WORDS})\b", t)                  # third, fifth
    if m:
        return ORDINALS[m.group(1)]
    m = re.search(r"\b(?:number|video|no\.?)\s*(\d+)\b", t)   # number 3, video 3
    return int(m.group(1)) if m else None


def _clean_query(q):
    q = re.sub(r"\b\d+(?:st|nd|rd|th)\b", " ", q, flags=re.I)
    q = re.sub(rf"\b(?:{_ORD_WORDS})\b", " ", q, flags=re.I)
    q = re.sub(r"\b(?:number|no\.?)\s*\d+\b", " ", q, flags=re.I)
    q = re.sub(r"\bvideos?\b", " ", q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip()


def _extract_query(text):
    q = re.sub(r"[^\w\s']", " ", text)
    q = _LEAD.sub("", q)
    q = re.sub(r"\b(?:on|in)\s+youtube\b", " ", q, flags=re.I)
    q = _clean_query(q)
    if q.lower() in {"one", "ones", "it", "that", "that one", "this one"}:
        return ""                                # "play the second one" -> use last results
    return q

_NUM_WORDS = {"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "sixty": 60}
_NUM_PAT = r"\d+|" + "|".join(_NUM_WORDS)


def _control(text):
    """Recognise playback commands with plain rules (instant, no model needed)."""
    t = re.sub(r"[^\w\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?", "", t)

    def call(action, seconds=10):
        return {"tool": "control_youtube", "args": {"action": action, "seconds": seconds}}

    # skip / rewind N seconds
    m = re.search(rf"\b({_NUM_PAT})\s*(seconds?|secs?|minutes?|mins?)\b", t)
    if m and re.search(r"\b(skip|forward|ahead|rewind|back|backward|backwards)\b", t):
        n = int(m.group(1)) if m.group(1).isdigit() else _NUM_WORDS[m.group(1)]
        if m.group(2).startswith("min"):
            n *= 60
        back = re.search(r"\b(rewind|back|backward|backwards)\b", t)
        return call("back" if back else "forward", n)
    if re.fullmatch(r"(?:skip |go |jump |fast )?(?:forward|ahead)", t):
        return call("forward")
    if re.fullmatch(r"rewind|(?:go |skip |jump )?back(?:ward)?", t):
        return call("back")

    # pause / resume
    if re.search(r"\b(pause|hold on)\b", t) or re.fullmatch(
            r"stop(?: the)?(?: video| music| song)?", t):
        return call("pause")
    if re.fullmatch(r"resume|continue|unpause|play|play (?:the )?(?:video|song|music)"
                    r"|play (?:it )?again|start (?:the )?video", t):
        return call("resume")

    # next / previous video
    if re.fullmatch(r"(?:play |go to |skip to |skip )?(?:the )?next"
                    r"(?: video| one| song| result| track)?", t):
        return call("next")
    if re.fullmatch(r"(?:play |go to |go back to )?(?:the )?(?:previous|last|prior)"
                    r"(?: video| one| song| result| track)?", t):
        return call("previous")
    return None

_SITE_WORDS = (r"google images|stack overflow|hugging face|stackoverflow|huggingface|"
               r"amazon|flipkart|github|wikipedia|wiki|reddit|kaggle|leetcode|"
               r"images|pictures|photos")


def _web(text):
    """Recognise website, site-search and Google commands with plain rules."""
    t = re.sub(r"[^\w\s.']", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip().strip(".")
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?", "", t)
    if "youtube" in t:
        return None                      # YouTube has its own tools

    def site_call(site, query):
        return {"tool": "search_site", "args": {"site": site, "query": query.strip()}}

    # "search amazon for headphones", "find github voice assistant"
    m = re.fullmatch(
        rf"(?:search|look up|find|show me)(?: on| in)? ({_SITE_WORDS})(?: for| of)? (.+)", t)
    if m:
        return site_call(m.group(1), m.group(2))
    # "search headphones on amazon"
    m = re.fullmatch(
        rf"(?:search|look up|find|show me)(?: for)? (.+?) (?:on|in|at) ({_SITE_WORDS})", t)
    if m:
        return site_call(m.group(2), m.group(1))
    # "images of northern lights", "google pictures of cats"
    m = re.fullmatch(
        r"(?:search |show me |find |look up |google )?(?:images|pictures|photos) (?:of|for) (.+)", t)
    if m:
        return site_call("google images", m.group(1))

    # Google search
    m = (re.fullmatch(r"(?:search|look up|find)(?: on)? google (?:for )?(.+)", t)
         or re.fullmatch(r"(?:search|look up|find) (?:for )?(.+?) (?:on|in) google", t)
         or re.fullmatch(r"google(?: search)?(?: for)? (.+)", t))
    if m:
        return {"tool": "google_search", "args": {"query": m.group(1).strip()}}

    # open a website
    m = re.fullmatch(
        r"(?:open|launch|go to|visit|take me to)(?: the)? (.+?)(?: (?:website|site|page))?", t)
    if m and resolve_site(m.group(1)):
        return {"tool": "open_website", "args": {"name": m.group(1).strip()}}
    return None

_FOLDER_WORDS = "downloads|documents|desktop|videos|pictures|music"
_KIND_OF = {
    "video": "video", "movie": "video", "film": "video",
    "song": "audio", "music": "audio", "audio": "audio",
    "photo": "image", "picture": "image", "image": "image",
    "pdf": "document", "document": "document", "presentation": "document",
    "spreadsheet": "document", "file": "any",
}
_KIND_PAT = "|".join(_KIND_OF)

def _desktop(text):
    """Recognise File Explorer and app commands with plain rules."""
    t = re.sub(r"[^\w\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?", "", t)

    def explorer(location):
        return {"tool": "open_file_explorer", "args": {"location": location}}

    if re.fullmatch(r"(?:open|launch|start|show)(?: the)?(?: my)? "
                    r"(?:file explorer|explorer|file manager|files|this pc|my computer)", t):
        return explorer("")
    m = re.fullmatch(rf"(?:open|show|go to|take me to)(?: the)?(?: my)? "
                     rf"({_FOLDER_WORDS})(?: folder)?", t)
    if m:
        return explorer(m.group(1))

    m = re.fullmatch(
        rf"(open|find|locate)(?: the| my| a)? ({_KIND_PAT})s?(?: file)?"
        rf"(?: called| named| with name| of)? (.+)", t)
    if m:
        verb, kind_word, name = m.groups()
        name = re.sub(r"\s+(?:on|from|in) (?:my )?(?:pc|computer|laptop|system)$", "", name).strip()
        kind = _KIND_OF[kind_word]
        if verb == "open" and name:
            return {"tool": "open_file", "args": {"name": name, "kind": kind}}
        if verb in ("find", "locate") and kind in ("any", "document") and name:
            return {"tool": "find_files", "args": {"name": name, "kind": kind}}

    m = re.fullmatch(r"(?:open|launch|start|run)(?: the)?(?: my)? (.+?)(?: app| application)?", t)
    if m and resolve_app(m.group(1)):
        return {"tool": "open_app", "args": {"name": m.group(1).strip()}}
    return None

_MODE_PATTERNS = {
    "walking": r"walking|on foot",
    "driving": r"driving|by car",
    "transit": r"transit|public transport|by bus|by train",
    "bicycling": r"cycling|bicycling|by bike|by bicycle",
}


def _maps(text):
    """Recognise map and direction commands with plain rules."""
    t = re.sub(r"[^\w\s.']", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip().strip(".")
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?", "", t)

    def directions(dest, origin="", mode=""):
        return {"tool": "maps_directions",
                "args": {"destination": dest.strip(), "origin": origin.strip(), "mode": mode}}

    # directions (a travel mode like "walking" or "by car" is pulled out first)
    mode = ""
    if re.search(r"\b(?:directions?|route|navigate|reach|get to)\b", t):
        for name, pat in _MODE_PATTERNS.items():
            if re.search(rf"\b(?:{pat})\b", t):
                mode = name
                t = re.sub(rf"\b(?:{pat})\b", " ", t)
        t = re.sub(r"\s+", " ", t).strip()

        m = re.fullmatch(
            r"(?:(?:get|give me|show me|show|find) )?(?:the )?(?:directions?|route|navigate)"
            r"(?: from (.+?))? to (.+)", t)
        if m:
            return directions(m.group(2), m.group(1) or "", mode)
        m = re.fullmatch(r"how (?:do i|can i|to) (?:get|go) (?:from (.+?) )?to (.+)", t)
        if m:
            return directions(m.group(2), m.group(1) or "", mode)
        m = re.fullmatch(r"how (?:do i|can i|to) reach (.+)", t)
        if m:
            return directions(m.group(1), "", mode)

    # show a place / search the map
    m = (re.fullmatch(r"(?:show|find|locate|search for|look up)(?: me)? (.+?) (?:on|in) (?:google )?maps", t)
         or re.fullmatch(r"(?:search |open )?(?:google )?maps (?:for )?(.+)", t)
         or re.fullmatch(r"where is (.+)", t))
    if m:
        return {"tool": "maps_search", "args": {"query": m.group(1).strip()}}

    # "restaurants near me"
    m = re.fullmatch(
        r"(?:(?:find|show me|show|search for|look for|locate|google) )?(?:the )?(.+ near(?: me|by)?)", t)
    if m:
        return {"tool": "maps_search", "args": {"query": m.group(1).strip()}}
    return None

def _info(text):
    """Recognise time, date and weather questions with plain rules."""
    t = text.lower().replace("'", "")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?"
               r"(?:tell me |show me |give me )?", "", t)

    if re.fullmatch(r"(?:what(?:s| is)? )?(?:the )?(?:current )?time(?: is it)?"
                    r"(?: now| right now| please)?", t):
        return {"tool": "get_time", "args": {}}

    if (re.fullmatch(r"(?:what(?:s| is) )?(?:the |todays )?date(?: today)?", t)
            or re.fullmatch(r"(?:what|which) day (?:is it|is today)(?: today)?", t)):
        return {"tool": "get_date", "args": {}}

    m = re.fullmatch(
        r"(?:(?:whats|what is|hows|how is) (?:the )?)?(?:weather|temperature)(?: like)?"
        r"(?: (?:in|at|for) (.+?))?(?: (?:today|now|right now|currently|outside))?", t)
    if m:
        return {"tool": "get_weather", "args": {"city": (m.group(1) or "").strip()}}
    return None

def _system(text):
    """Recognise volume, screenshot, battery, lock and settings commands."""
    t = re.sub(r"[^\w\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?", "", t)

    # --- volume ---
    if re.search(r"\b(?:un ?mute)\b|\bmute\b", t) and len(t.split()) <= 6:
        return {"tool": "volume", "args": {"action": "mute", "amount": 1}}
    if re.search(r"\b(?:volume|sound)\b|\bturn it (?:up|down)\b|\b(?:louder|quieter)\b", t):
        m = re.search(r"\b(\d{1,2})\s*(?:percent|%)", text.lower())
        steps = max(1, int(m.group(1)) // 2) if m else 5
        if re.search(r"\b(?:up|increase|raise|louder|higher|more)\b", t):
            return {"tool": "volume", "args": {"action": "up", "amount": steps}}
        if re.search(r"\b(?:down|decrease|lower|reduce|quieter|less)\b", t):
            return {"tool": "volume", "args": {"action": "down", "amount": steps}}

    # --- screenshot ---
    if re.fullmatch(r"(?:(?:take|capture|grab)(?: a| the)? )?(?:screen ?shot|screen capture)"
                    r"|(?:capture|grab)(?: the)? screen", t):
        return {"tool": "take_screenshot", "args": {}}

    # --- battery ---
    if (re.search(r"\bbattery\b", t) and len(t.split()) <= 8) or re.fullmatch(
            r"is (?:my )?(?:laptop|pc|computer) (?:charging|plugged in)", t):
        return {"tool": "battery_status", "args": {}}

    # --- lock ---
    if re.fullmatch(r"lock(?: the| my)?(?: screen| pc| computer| laptop| system| windows)", t):
        return {"tool": "lock_screen", "args": {}}

    # --- settings pages ---
    m = re.fullmatch(r"(?:(?:open|show|go to|take me to) )?(?:(?:the|my) )?"
                     r"(wi fi|wifi|bluetooth|display|sound|battery|network) settings", t)
    if m:
        return {"tool": "open_settings", "args": {"page": m.group(1)}}
    return None

def _clean_cmd(text):
    t = re.sub(r"[^\w\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?", "", t)


def is_yes(text):
    t = _clean_cmd(text)
    return bool(re.fullmatch(
        r"(?:yes|yeah|yep|yup|sure|confirm|confirmed|do it|go ahead|okay|ok)"
        r"(?: please| do it| go ahead| shut ?down| restart)?", t))


def is_no(text):
    return bool(re.fullmatch(r"(?:no|nope|nah|cancel|never mind|don t|do not)(?: please)?",
                             _clean_cmd(text)))


def _power(text):
    """Recognise shutdown, restart and cancel commands (the agent asks for confirmation)."""
    t = _clean_cmd(text)
    if re.fullmatch(r"(?:(?:shut ?down|turn off|power off)(?: the| my)? "
                    r"(?:pc|computer|laptop|system|windows)|shut ?down)", t):
        return {"tool": "request_power", "args": {"action": "shutdown"}}
    if re.fullmatch(r"(?:(?:restart|reboot)(?: the| my)? (?:pc|computer|laptop|system|windows)|reboot)", t):
        return {"tool": "request_power", "args": {"action": "restart"}}
    if re.fullmatch(r"(?:cancel|abort|stop)(?: the| my)? (?:pc |computer |laptop |system )?"
                    r"(?:shut ?down|restart|reboot)(?: please)?", t):
        return {"tool": "cancel_power", "args": {}}
    return None

_W_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
            "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
            "eighteen": 18, "nineteen": 19}
_W_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
           "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUM = r"-?\d+(?:\.\d+)?"
_UNIT_RE = r"[a-z]+(?: [a-z]+){0,3}?"
_OPS = [(r"\b(?:plus|added to|add)\b", "+"),
        (r"\b(?:minus|subtract|subtracted by)\b", "-"),
        (r"\b(?:times|multiplied by|multiply by|x|into)\b", "*"),
        (r"\b(?:divided by|divide by|over)\b", "/")]
_SYM_WORDS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by", "**": "to the power of"}


def _words_to_digits(t):
    toks, out, i = t.split(), [], 0
    while i < len(toks):
        w = toks[i]
        if w in _W_TENS:
            val = _W_TENS[w]
            if i + 1 < len(toks) and 0 < _W_UNITS.get(toks[i + 1], 0) < 10:
                val += _W_UNITS[toks[i + 1]]
                i += 1
            out.append(str(val))
        elif w in _W_UNITS:
            out.append(str(_W_UNITS[w]))
        elif w in ("hundred", "thousand"):
            mult = 100 if w == "hundred" else 1000
            if out and out[-1].isdigit():
                out[-1] = str(int(out[-1]) * mult)
            else:
                out.append(str(mult))
        else:
            out.append(w)
        i += 1
    return " ".join(out)


def _known_unit(u):
    n = _norm_unit(u)
    return n in _UNITS or n in _TEMPS


def _calc(expr, label=""):
    return {"tool": "calculate", "args": {"expression": expr, "label": label}}


def _conv(value, a, b):
    return {"tool": "convert_units",
            "args": {"value": float(value), "from_unit": a, "to_unit": b}}


def _math(text):
    """Recognise arithmetic, percentages and unit conversions with plain rules."""
    t = text.lower().replace("'", "").replace("\u2019", "")
    t = t.replace("%", " percent ").replace("\u00d7", " times ").replace("\u00f7", " divided by ")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)          # 2,400 -> 2400
    t = re.sub(r"[?!,;:]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = _words_to_digits(t)
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?"
               r"(?:(?:calculate|compute|solve|work out|tell me|what is|whats|how much is|find) )*",
               "", t).strip().rstrip(".")

    m = re.fullmatch(rf"({_NUM}) percent of ({_NUM})", t)
    if m:
        return _calc(f"{m.group(1)}/100*{m.group(2)}", f"{m.group(1)} percent of {m.group(2)}")
    m = re.fullmatch(rf"(?:the )?square root of ({_NUM})", t)
    if m:
        return _calc(f"sqrt({m.group(1)})", f"the square root of {m.group(1)}")
    m = re.fullmatch(rf"({_NUM}) (squared|cubed)", t)
    if m:
        return _calc(f"{m.group(1)}**{2 if m.group(2) == 'squared' else 3}",
                     f"{m.group(1)} {m.group(2)}")
    m = re.fullmatch(rf"(?:the )?square of ({_NUM})", t)
    if m:
        return _calc(f"{m.group(1)}**2", f"the square of {m.group(1)}")
    m = re.fullmatch(rf"({_NUM}) (?:to the power(?: of)?|raised to(?: the power(?: of)?)?|power) ({_NUM})", t)
    if m:
        return _calc(f"{m.group(1)}**{m.group(2)}", f"{m.group(1)} to the power of {m.group(2)}")

    # unit conversions
    m = re.fullmatch(rf"(?:convert )?({_NUM}) ({_UNIT_RE}) (?:to|in|into|as) ({_UNIT_RE})", t)
    if m and _known_unit(m.group(2)) and _known_unit(m.group(3)):
        return _conv(m.group(1), m.group(2), m.group(3))
    m = re.fullmatch(rf"how many ({_UNIT_RE}) (?:(?:are|is) (?:there )?)?(?:in )?({_NUM}) ({_UNIT_RE})", t)
    if m and _known_unit(m.group(1)) and _known_unit(m.group(3)):
        return _conv(m.group(2), m.group(3), m.group(1))

    # plain arithmetic: 45 times 12, 100 divided by 8, 12 + 30 ...
    e = t
    for pat, sym in _OPS:
        e = re.sub(pat, f" {sym} ", e)
    e = e.replace("^", "**")
    if not re.fullmatch(r"[\d\s.+\-*/()]+", e) or not re.search(r"\d", e) \
            or not re.search(r"[+\-*/]", e):
        return None
    expr = re.sub(r"\s+", "", e)
    toks = re.findall(r"\d+(?:\.\d+)?|\*\*|[+\-*/()]", expr)
    label = ""
    if len(toks) == 3 and toks[1] in _SYM_WORDS:
        label = f"{toks[0]} {_SYM_WORDS[toks[1]]} {toks[2]}"
    return _calc(expr, label)

_NO_NAME = {"this", "it", "that", "window", "this window", "that window", "tab", "this tab",
            "everything", "all", "all windows", "windows", "app", "this app"}


def _hardware(text):
    """Window management, closing apps, brightness and Bluetooth with plain rules."""
    t = re.sub(r"[^\w\s]", " ", text.lower().replace("'", ""))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could|would) you )?", "", t)

    def call(_tool, **args):
        return {"tool": _tool, "args": args}

    def ask(verb):
        return {"tool": "none",
                "reply": f"Which app should I {verb}? For example, say {verb} Notepad."}

    # --- show the desktop ---
    if re.fullmatch(r"(?:show|go to)(?: me)?(?: the| my)? desktop"
                    r"|(?:minimi[sz]e|hide) (?:all|everything|all (?:the )?windows)", t):
        return call("show_desktop")

    # --- previous window (Alt+Tab) ---
    if re.fullmatch(r"(?:switch|change|toggle)(?: to)?(?: the)?(?: other| another| next| previous| last)?"
                    r" (?:windows?|apps?|applications?)"
                    r"|(?:go )?back to the (?:previous|last) (?:window|app)"
                    r"|(?:previous|last) (?:window|app)|alt tab|switch back", t):
        return call("switch_window", name="")

    # --- switch to a named window ---
    m = (re.fullmatch(r"switch(?: over)? to (?:the |my )?(.+?)(?: window| app| application)?", t)
         or re.fullmatch(r"(?:bring up|focus on|focus) (?:the |my )?(.+?)(?: window| app| application)?", t)
         or re.fullmatch(r"bring (?:the |my )?(.+?)(?: window| app| application)? to the front", t)
         or re.fullmatch(r"go to (?:the |my )?(.+?) (?:window|app|application)", t)
         or re.fullmatch(r"show (?:me )?(?:the |my )?(.+?) (?:window|app|application)", t))
    if m and m.group(1) not in _NO_NAME:
        return call("switch_window", name=m.group(1))

    # --- minimize / maximize / restore ---
    m = re.fullmatch(r"(minimi[sz]e|maximi[sz]e|restore)(?: the| my)? (.+?)(?: window| app| application)?", t)
    if m:
        action = {"minimi": "minimize", "maximi": "maximize", "restor": "restore"}[m.group(1)[:6]]
        if m.group(2) in _NO_NAME:
            return ask(action)
        return call("window_action", action=action, name=m.group(2))

    # --- close an app ---
    m = re.fullmatch(r"(?:close|quit|exit)(?: the| my)? (.+?)(?: window| app| application| program)?", t)
    if m:
        if m.group(1) in _NO_NAME:
            return ask("close")
        return call("window_action", action="close", name=m.group(1))

    # --- brightness ---
    if "setting" not in t and re.search(
            r"\bbrightness\b|\bbrighter\b|\bdimmer\b|\bdim\b|\bhow bright\b", t):
        tb = _words_to_digits(t)
        by = re.search(r"\bby (\d{1,3})\b", tb)
        to = (re.search(r"\b(?:to|at) (\d{1,3})\b", tb)
              or re.search(r"\bbrightness (\d{1,3})\b", tb))
        if to:
            return call("brightness", action="set", amount=int(to.group(1)))
        if re.search(r"\b(?:maximum|max|full|highest)\b", tb):
            return call("brightness", action="set", amount=100)
        if re.search(r"\b(?:minimum|min|lowest)\b", tb):
            return call("brightness", action="set", amount=10)
        step = int(by.group(1)) if by else 10
        if re.search(r"\b(?:up|increase|raise|higher|more|brighter|brighten)\b", tb):
            return call("brightness", action="up", amount=step)
        if re.search(r"\b(?:down|decrease|lower|reduce|less|dimmer|dim|darker)\b", tb):
            return call("brightness", action="down", amount=step)
        if re.search(r"\b(?:what|whats|how|check|current|level)\b", tb):
            return call("brightness", action="status")

    # --- bluetooth ---
    if "bluetooth" in t and "setting" not in t:
        if re.match(r"(?:is|check|what|whats|how)\b", t) or "status" in t:
            return call("bluetooth", action="status")
        if re.search(r"\b(?:off|disable|stop|deactivate)\b", t):
            return call("bluetooth", action="off")
        if re.search(r"\b(?:on|enable|start|activate)\b", t):
            return call("bluetooth", action="on")
    return None
_FOLDER_ALIASES = {
    "download": "downloads", "downloads": "downloads",
    "document": "documents", "documents": "documents", "docs": "documents", "doc": "documents",
    "desktop": "desktop",
    "video": "videos", "videos": "videos",
    "picture": "pictures", "pictures": "pictures", "photo": "pictures", "photos": "pictures",
    "music": "music",
}


def _folder(text):
    """'open documents', 'open the documents folder', 'open my downloads' ..."""
    t = re.sub(r"[^\w\s]", " ", text.lower().replace("'", ""))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok) )?(?:jarvis )?(?:please )?(?:(?:can|could|would) you )?", "", t)
    t = re.sub(r"\b(?:the|my|a|an|folder|directory|please)\b", " ", t)
    t = " ".join(t.split())
    m = re.fullmatch(r"(?:open|launch|start|take me to) (\w+)", t)
    if m and m.group(1) in _FOLDER_ALIASES:
        return {"tool": "open_file_explorer", "args": {"location": _FOLDER_ALIASES[m.group(1)]}}
    return None

HIGH, MID, HIGH_RISKY = 0.80, 0.50, 0.92       # act / ask / (closing apps needs more certainty)
RISKY = {"close_app"}
MISSED_LOG = Path(__file__).resolve().parent.parent / "data" / "missed.log"


def _log_missed(text, g, note=""):
    try:
        MISSED_LOG.parent.mkdir(exist_ok=True)
        with open(MISSED_LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {g['intent']} {g['conf']:.2f} | {text} | {note}\n")
    except OSError:
        pass


def _play_rule(text):
    """'play believer', 'open youtube and play ...' without calling the slow model."""
    t = " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("'", "")).split())
    if not re.match(r"^(?:(?:hey |ok )?jarvis )?(?:please )?(?:(?:can|could) you )?"
                    r"(?:(?:open|launch) youtube (?:and )?)?(?:play|put on|start playing)\b", t):
        return None
    pos = _find_position(text)
    q = _extract_query(text)
    if q and SONG_HINT.search(text):
        q = re.sub(r"\b(songs?|music)\b", " ", q, flags=re.I)
        q = re.sub(r"\s+", " ", q).strip()
        if q and "official" not in q.lower():
            q += " official video"
    if not q and pos is None:
        return None
    if q and pos is None:
        return {"tool": "search_youtube", "args": {"query": q}}
    return {"tool": "play_youtube_video", "args": {"query": q, "position": pos or 1}}


def _screen_followup(text: str) -> bool:
    """True when text is a contextual follow-up referring to recent screen/chat context."""
    t = re.sub(r"[^\w\s']", " ", text.lower().replace("\u2019", "'"))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok|okay) )?(?:jarvis )?(?:please )?(?:(?:can|could|would) you )?", "", t)
    t_nopunct = t.replace("'", "")

    # Explicit re-capture request must still trigger a fresh capture, not reuse old context
    if re.search(r"\b(?:look at|check|read|capture|recheck) (?:my |the )?screen\b|\bscreen dekho\b|\bagain\b", t_nopunct):
        if not re.fullmatch(r"(?:can you )?explain (?:it|that|this) again", t_nopunct):
            return False

    return bool(
        re.fullmatch(
            r"(?:explain|summarize|describe|clarify)(?: this| that| it)?(?: further| more| again| simply)?"
            r"|tell me more(?: about (?:this|that|it|that image|the image|the error|the code))?"
            r"|what does (?:this|that|it)(?: line| part| error| code| message)? (?:mean|do|say)"
            r"|what (?:is|was) (?:this|that)"
            r"|why is (?:it|this) showing (?:this|that)(?: error)?"
            r"|what happens next"
            r"|give me an example"
            r"|what is the difference between these two"
            r"|explain the previous (?:part|line|section)"
            r"|how (?:can|do) i fix (?:this|it|that)",
            t_nopunct,
        )
    )


def _screen(text):
    """Recognise explicit screen-awareness requests, ambiguous requests, and cancellations."""
    raw = text.strip()
    t = re.sub(r"[^\w\s']", " ", text.lower().replace("\u2019", "'"))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok|okay) )?(?:jarvis )?(?:please )?(?:(?:can|could|would) you )?", "", t)
    t_nopunct = t.replace("'", "")

    # 1. Cancellation
    if re.fullmatch(
        r"(?:cancel|abort|stop)(?: the)? screen(?: analysis| capture| reading)?", t_nopunct
    ):
        return {"tool": "cancel_screen", "args": {}}

    # 2. Canonical Groq command form: "look at my screen and answer: <question>"
    m = re.match(r"look at (?:my |the )?screen and answer\s*[:\-]?\s*(.+)$", raw, re.I)
    if m:
        return {"tool": "screen_qa", "args": {"question": m.group(1).strip()}}

    # Never hijack existing screenshot or lock-screen commands
    if re.search(r"\b(?:screen ?shot|screen capture|lock(?: the| my)? screen)\b", t_nopunct):
        return None

    # 3. Ambiguous deictic requests -> ask before capturing
    if re.fullmatch(
        r"(?:explain|summarize|read|check|describe|look at) (?:this|it)"
        r"|(?:what is|whats|what does) (?:this|it)(?: mean| say)?"
        r"|(?:yeh|ye) (?:kya hai|samjhao|padho)",
        t_nopunct,
    ):
        return {"tool": "confirm_screen", "args": {"question": raw}}

    # 4. Explicit screen / visible-content requests (English + Hinglish)
    explicit_screen = bool(
        re.search(r"\b(?:on|in|at) (?:my |the )?screen\b", t_nopunct)
        or re.search(r"\b(?:look at|read|check|describe|explain|summarize) (?:my |the )?screen\b", t_nopunct)
        or re.search(r"\b(?:screen (?:par|pe|mein|me)|meri screen|mere screen|yeh screen|is screen)\b", t_nopunct)
        or re.search(r"\bscreen dekho\b", t_nopunct)
        or re.search(r"\b(?:what am i|what i am|what im) looking at\b", t_nopunct)
    )
    visible_target = bool(
        re.search(
            r"\b(?:this|these|yeh|ye|is)\s+(?:error|issue|bug|exception|traceback|warning|"
            r"code|function|script|webpage|web page|page|site|article|document|doc|pdf|"
            r"message|popup|dialog|terminal|output|chart|graph)\b",
            t_nopunct,
        )
    )
    if explicit_screen or visible_target:
        q = raw
        if re.fullmatch(
            r"(?:look at|check|read|describe) (?:my |the )?screen|screen dekho", t_nopunct
        ):
            q = "Summarize what is currently on my screen."
        return {"tool": "screen_qa", "args": {"question": q}}

    return None


def _rules(user_text):
    """Every exact rule, in order. If you never added _folder earlier, delete it from this list."""
    for fn in (_control, _power, _folder, _info, chat_route, _math, _system,
               _screen, _hardware, _desktop, _maps, _web, _play_rule):
        r = fn(user_text)
        if r:
            return r
    return None

def is_clear(text):
    """True if the exact rules or the classifier understand this sentence with confidence."""
    if _rules(text):
        return True
    g = slots.interpret(text)
    return bool(g["command"]) and not g["ask"] and g["intent"] != "other" and g["conf"] >= HIGH

_MEDIA_CTX = re.compile(r"\b(?:video|song|music|youtube|track|playback|gaana|gana)\b", re.I)
_MEDIA_INTENTS = {"pause", "resume", "next", "previous"}


def _decide(user_text: str, history=None) -> dict:
    r = _rules(user_text)
    if r:
        return r

    # 1) the fast local classifier acts alone only when it is very sure
    g = slots.interpret(user_text)
    if g["intent"] in _MEDIA_INTENTS and len(user_text.split()) > 4 and not _MEDIA_CTX.search(user_text):
        g = {"intent": "other", "conf": 0.0, "command": None, "ask": None}
    cmd_rule = _rules(g["command"]) if (g["command"] and g["intent"] != "other") else None
    if cmd_rule and not g["ask"]:
        need = HIGH_RISKY if g["intent"] in RISKY else HIGH
        if g["conf"] >= need:
            print(f"[JARVIS] understood as {g['command']!r} ({g['intent']} {g['conf']:.2f})")
            if g["intent"] == "screen_qa":
                return {"tool": "screen_qa", "args": {"question": user_text.strip()}}
            return cmd_rule

    # 2) the hosted model: flexible understanding and real conversation
    if llm_remote.available():
        h = llm_remote.ask(user_text, hist.plain_messages(), topic_hint=hist.topic_summary())
        if h:
            if "reply" in h:
                return {"tool": "none", "reply": h["reply"]}
            command = h["command"]
            r = _rules(command)
            if not r:
                g2 = slots.interpret(command)
                if g2["command"] and g2["intent"] != "other" and g2["conf"] >= MID:
                    r = _rules(g2["command"])
            _log_missed(user_text, g, f"hosted -> {command}")
            if r:
                print(f"[JARVIS] hosted model understood {user_text!r} as {command!r}")
                return r
            return {"tool": "none", "reply": "Sorry, I can't do that yet."}

    # 3) fallback when the hosted model is unavailable: ask first, then the local model
    if g["intent"] != "other" and g["conf"] >= MID:
        if g["ask"]:
            return {"tool": "none", "reply": g["ask"]}
        if cmd_rule:
            return {"tool": "confirm_intent",
                    "args": {"command": g["command"],
                             "question": f"Did you mean: {g['command']}? Say yes or no."}}
    _log_missed(user_text, g, "local model")

    if "youtube" in user_text.lower():
        today = datetime.now().strftime("%A, %d %B %Y")
        tail = [{"role": "system", "content": f"Today is {today}. The user lives in {HOME_CITY}, India."}]
        tail += list((history or [])[-8:])
        tail.append({"role": "user", "content": user_text})
        d = _parse(_generate(tail))
        if d["tool"] == "open_youtube" and "youtube" not in user_text.lower():
            return {"tool": "none", "reply": "Sorry, I don't know how to open that yet."}
        if d["tool"] == "play_youtube_video":
            pos = _find_position(user_text)
            q = _extract_query(user_text)
            if q and pos is None:
                return {"tool": "search_youtube", "args": {"query": q}}
            d["args"] = {"query": q, "position": pos or 1}
        return d

    try:
        reply = _generate_chat(user_text, hist.plain_messages(), hist.topic_summary())
    except Exception as e:
        print(f"[JARVIS] local model error ({type(e).__name__}: {str(e)[:120]})")
        reply = ""
    if not reply:
        return {
            "tool": "none",
            "reply": "I'm having trouble reaching my AI models right now. Please try again in a moment.",
        }
    return {"tool": "none", "reply": llm_remote._tidy(reply)}

async def decide(user_text: str, history=None) -> dict:
    
    """Async wrapper so the server isn't blocked while the model thinks."""
    return await asyncio.to_thread(_decide, user_text, history)




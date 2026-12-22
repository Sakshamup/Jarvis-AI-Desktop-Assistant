import difflib
import re
from .intent import classify
from .intent_data import APPS, CITIES, INTENTS, PLACES, PREFIX, QUERIES, SLOTS, SUFFIX, norm

FUNCTION = set("""ko ka ki ke pe par mein me ne se to the a an for on in of and or with at my your
please yaar bhai ji na toh zara thoda ab abhi jaldi mujhe mere meri liye hamare""".split())
_ENTITY_SLOTS = {"app", "q", "city", "place", "n", "pct", "site"}
_ENTITY_WORDS = set(norm(" ".join(APPS + QUERIES + CITIES + PLACES)).split())
_AFFIX = set(norm(" ".join(PREFIX + SUFFIX)).split())
_EXTRA_TRIGGERS = {"play_media": {"youtube"}, "search_web": set(SLOTS["site"])}
_cache = {}

APP_ALIASES = {
    "whats up": "whatsapp", "works app": "whatsapp", "what sapp": "whatsapp", "whats app": "whatsapp",
    "snap chat": "snapchat", "v s code": "vs code", "be s code": "vs code", "vscode": "vs code",
    "visual studio code": "vs code", "note pad": "notepad", "google chrome": "chrome",
    "insta gram": "instagram", "face book": "facebook", "you tube": "youtube", "git hub": "github",
    "linked in": "linkedin", "link din": "linkedin", "file manager": "file explorer",
    "cmd": "command prompt", "calc": "calculator",
}
FIXED = {
    "time": "what time is it", "date": "what's the date", "battery": "what's my battery",
    "screenshot": "take a screenshot", "volume_up": "volume up", "volume_down": "volume down",
    "mute": "mute", "brightness_up": "brightness up", "brightness_down": "brightness down",
    "bluetooth_on": "turn on bluetooth", "bluetooth_off": "turn off bluetooth",
    "pause": "pause the video", "resume": "resume", "next": "next video", "previous": "previous video",
    "joke": "tell me a joke", "fact": "tell me a fun fact", "greeting": "hello",
    "how_are_you": "how are you", "who_are_you": "who are you", "thanks": "thank you", "bye": "bye",
    "shutdown": "shut down the computer", "restart": "restart the computer",
    "screen_qa": "look at my screen",
}
_VERB = {"open_app": "open", "close_app": "close", "switch_window": "switch to"}
_ASK = {"open_app": "Which app should I open?", "close_app": "Which app should I close?",
        "switch_window": "Which window should I switch to?"}
_NOT_CITY = {"bahar", "baahar", "outside", "today", "aaj", "kal", "abhi"}
_SITE_RE = re.compile(r"\b(?:(?:on|in|at|pe|par|mein|me) (google|amazon|flipkart|github|wikipedia)"
                      r"|(google|amazon|flipkart|github|wikipedia) (?:pe|par|mein|me|on))\b")


def _scaffold(label):
    """(words that belong to the command itself, words that mark where the target ends)."""
    if label not in _cache:
        words = set()
        for t in INTENTS[label]:
            t = re.sub(r"\{(\w+)\}",
                       lambda m: " " if m.group(1) in _ENTITY_SLOTS else " ".join(SLOTS[m.group(1)]), t)
            words |= set(norm(t).split())
        triggers = (words - FUNCTION - _AFFIX - _ENTITY_WORDS) | _EXTRA_TRIGGERS.get(label, set())
        _cache[label] = (words | _AFFIX | FUNCTION | triggers, triggers)
    return _cache[label]


def _free_slot(tokens, label):
    """The words that are left once the command words at the start and end are taken away."""
    scaffold, triggers = _scaffold(label)
    i = 0
    while i < len(tokens) and tokens[i] in scaffold:
        i += 1
    out = []
    for w in tokens[i:]:
        if w in triggers:
            break
        out.append(w)
    while out and out[-1] in FUNCTION:
        out.pop()
    return " ".join(out)


def _find_entity(tokens, pool, cutoff=0.82):
    for ent in sorted(pool, key=lambda e: -len(e.split())):
        k = len(ent.split())
        target = ent.replace(" ", "")
        for i in range(len(tokens) - k + 1):
            window = "".join(tokens[i:i + k])
            if window == target:
                return ent
            if len(target) >= 5 and difflib.SequenceMatcher(None, window, target).ratio() >= cutoff:
                return ent
    return None


def _find_app(tokens):
    text = " " + " ".join(tokens) + " "
    for alias, canon in APP_ALIASES.items():
        if f" {alias} " in text:
            return canon
    return _find_entity(tokens, APPS)


def _extract_site(t):
    m = _SITE_RE.search(t)
    if not m:
        return t, None
    return " ".join((t[:m.start()] + " " + t[m.end():]).split()), (m.group(1) or m.group(2))


def _unknown_city(tokens):
    words = [w for w in _free_slot(tokens, "weather").split() if w not in _NOT_CITY]
    return " ".join(words) if 0 < len(words) <= 2 and len(" ".join(words)) >= 3 else None


def _build(intent, tokens, t, site):
    """(English command, question to ask) for an intent plus the words of the sentence."""
    if intent in FIXED:
        return FIXED[intent], None
    if intent in _VERB:
        target = _find_app(tokens) or _free_slot(tokens, intent)
        return (f"{_VERB[intent]} {target}", None) if target else (None, _ASK[intent])
    if intent == "play_media":
        q = _free_slot(tokens, intent)
        if not q:
            return None, "What should I play?"
        song = re.search(r"\b(gaana|gana|gaane|song|sunao|suna|sunna)\b", t)
        return (f"play the song {q}" if song else f"play {q}"), None
    if intent == "search_web":
        q = _free_slot(tokens, intent)
        return (f"search {site or 'google'} for {q}", None) if q else (None, "What should I search for?")
    if intent == "weather":
        city = _find_entity(tokens, CITIES) or _unknown_city(tokens)
        return (f"weather in {city}" if city else "what's the weather"), None
    if intent in ("directions", "where_is"):
        place = _free_slot(tokens, intent)
        if not place:
            return None, "Which place do you mean?"
        return (f"directions to {place}" if intent == "directions" else f"where is {place}"), None
    nums = re.findall(r"\d+", t)
    if intent == "brightness_set":
        return (f"set brightness to {nums[0]} percent", None) if nums else (None, "What brightness level do you want?")
    if intent in ("forward_n", "back_n"):
        n = nums[0] if nums else "10"
        return (f"skip {n} seconds" if intent == "forward_n" else f"go back {n} seconds"), None
    return None, None


def interpret(text):
    """{'intent', 'conf', 'command' (English, or None), 'ask' (a question, or None)}"""
    t = norm(text)
    intent, conf = classify(t)
    out = {"intent": intent, "conf": conf, "command": None, "ask": None}
    if intent == "other":
        return out
    site = None
    if intent == "search_web":
        t, site = _extract_site(t)
    out["command"], out["ask"] = _build(intent, t.split(), t, site)
    return out
import random
import re
import time

from langchain_core.tools import tool

import asyncio
import json
import urllib.request

USE_JOKE_API = True
USE_FACT_API = True


def _get_json(url, timeout=4):
    req = urllib.request.Request(url, headers={"User-Agent": "Jarvis/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _joke_from_api(kind):
    cats = "Programming" if kind == "tech" else "Misc,Programming,Pun"
    d = _get_json(f"https://v2.jokeapi.dev/joke/{cats}?safe-mode&lang=en")
    if d.get("error"):
        raise ValueError("joke api error")
    text = f"{d['setup']} {d['delivery']}" if d.get("type") == "twopart" else d["joke"]
    if len(text) > 300:                      # too long to say out loud
        raise ValueError("too long")
    return text.strip()


def _fact_from_api():
    d = _get_json("https://uselessfacts.jsph.pl/api/v2/facts/random?language=en")
    text = (d.get("text") or "").strip()
    if not text or len(text) > 300:
        raise ValueError("bad fact")
    return text

JOKES_GENERAL = [
    "Why don't scientists trust atoms? Because they make up everything.",
    "Why did the scarecrow win an award? He was outstanding in his field.",
    "What do you call fake spaghetti? An impasta.",
    "Why can't you trust stairs? They're always up to something.",
    "I'm reading a book about anti-gravity. It's impossible to put down.",
    "Why did the bicycle fall over? It was two tired.",
    "What do you call cheese that isn't yours? Nacho cheese.",
    "Why did the math book look so sad? It had too many problems.",
    "Parallel lines have so much in common. It's a shame they'll never meet.",
    "I told my suitcase there's no vacation this year. Now I'm dealing with emotional baggage.",
]
JOKES_TECH = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "There are only 10 kinds of people in the world: those who understand binary, and those who don't.",
    "A SQL query walks into a bar, sees two tables, and asks: can I join you?",
    "Why was the computer cold? It left its Windows open.",
    "How many programmers does it take to change a light bulb? None. It's a hardware problem.",
    "Why did the developer go broke? Because he used up all his cache.",
    "Why do Java developers wear glasses? Because they don't C sharp.",
    "My code has no bugs, only surprise features.",
    "What's a computer's favourite snack? Microchips.",
    "What did the router say to the doctor? It hurts when IP.",
    "Debugging is like being the detective in a crime movie where you are also the murderer.",
    "Why did the AI go to school? To improve its learning rate.",
    "I would tell you a UDP joke, but you might not get it.",
]
FACTS = [
    "Honey can last for thousands of years without spoiling, because it's low in water and quite acidic.",
    "A day on Venus is longer than its year. It spins once every 243 Earth days but circles the Sun in about 225.",
    "Octopuses have three hearts.",
    "Botanically, bananas are berries, but strawberries are not.",
    "The Eiffel Tower can grow up to about 15 centimetres taller in summer, because the metal expands in the heat.",
    "Wombats produce cube-shaped droppings.",
    "Sharks are older than trees. Sharks have been around for roughly 450 million years.",
    "Sunlight takes about 8 minutes and 20 seconds to reach the Earth.",
    "In 1947, engineers found a real moth stuck in a Harvard Mark II computer and taped it into their logbook. It's often called the first actual computer bug.",
    "The first website, made in 1991, is still online at CERN.",
    "Chess is believed to have started in India, as a game called chaturanga.",
    "The mathematician Brahmagupta wrote down the first known rules for using zero as a number, in India around the year 628.",
    "Lightning can be several times hotter than the surface of the Sun.",
    "A group of flamingos is called a flamboyance.",
    "Your brain is about 2 percent of your body weight, but it uses roughly 20 percent of your energy.",
    "The Great Wall of China is very hard to see from space with the naked eye, despite the popular myth.",
    "Sound can't travel through space, because there's no air to carry it.",
    "The programming language Python is named after Monty Python, not the snake.",
    "The first email was sent in 1971 by Ray Tomlinson, who also chose the @ symbol for addresses.",
    "Babies are born with around 300 bones, but adults have 206, because many of them fuse together.",
    "The shortest war in history, between Britain and Zanzibar in 1896, lasted less than an hour.",
    "Jupiter's Great Red Spot is a storm that has been raging for at least 150 years, and it's wider than the Earth.",
]

CAPABILITIES = ("I can play YouTube videos and control playback, open websites and apps, "
                "search Google, Maps and other sites, tell you the time, date and weather, "
                "do quick maths and unit conversions",
                "control your volume, take screenshots, check your battery, find files on your PC, "
                "and tell jokes and fun facts.")

SMALL_TALK = [
    (r"hello|hi|hey|hiya|howdy|yo|namaste|hello there|hi there|hey there",
     ["Hello! What can I do for you?", "Hi there! How can I help?", "Hey! I'm all ears."]),
    (r"good morning", ["Good morning! Ready when you are.", "Good morning! What's the plan for today?"]),
    (r"good afternoon", ["Good afternoon! How can I help?"]),
    (r"good evening", ["Good evening! What can I do for you?"]),
    (r"good night|goodnight", ["Good night! Sleep well.", "Good night! See you tomorrow."]),
    (r"how are you|how are you doing|how is it going|hows it going|how do you do|whats up|sup",
     ["I'm doing great, thanks for asking! How about you?",
      "All systems running smoothly. What can I do for you?"]),
    (r"who are you|what are you|what is your name|whats your name|tell me about yourself|introduce yourself",
     ["I'm Jarvis, your voice assistant. I run right here on your PC.",
      "My name is Jarvis. I'm a voice assistant that lives on your computer."]),
    (r"who made you|who created you|who built you|who developed you|who designed you|who is your creator|who is your developer",
     ["You built me, with a little help from Claude."]),
    (r"how old are you|when were you born|when were you made",
     ["I don't have a birthday, but I started life as a few lines of code on this PC."]),
    (r"thanks|thank you|thank you so much|thanks a lot|cheers|appreciate it",
     ["You're welcome!", "Anytime!", "Happy to help."]),
    (r"good job|well done|great job|nice work|you are awesome|youre awesome|you are great|youre great|you are the best|youre the best",
     ["Thank you, that means a lot!", "Thanks! I'll keep it up."]),
    (r"what can you do|what do you do|help|help me|what are your features|what are your skills|what commands do you know",
     [CAPABILITIES]),
    (r"bye|goodbye|see you|see you later|see you soon|talk to you later|catch you later",
     ["Goodbye! I'll be here when you need me.", "See you later!"]),
    (r"i am bored|im bored|bored",
     ["Let's fix that. Say tell me a joke, or tell me a fun fact."]),
    (r"are you real|are you alive|are you human|are you a robot|do you have feelings",
     ["I'm just software running on your PC, but I do my best to be good company."]),
    (r"sorry|my bad", ["No worries at all!"]),
    (r"are you there|can you hear me|you there",
     ["Yes, I'm here.", "Loud and clear."]),
]


class _Bag:
    """Hands out items in random order without repeats until all are used."""
    def __init__(self, items):
        self.items, self.queue = list(items), []

    def next(self):
        if not self.queue:
            self.queue = self.items[:]
            random.shuffle(self.queue)
        return self.queue.pop()


_JOKE_ALL = _Bag(JOKES_GENERAL + JOKES_TECH)
_JOKE_TECH = _Bag(JOKES_TECH)
_FACT = _Bag(FACTS)
_last = {"kind": None, "arg": "any", "at": 0.0}


def _remember(kind, arg="any"):
    _last.update(kind=kind, arg=arg, at=time.time())


@tool
async def tell_joke(kind: str = "any") -> str:
    """Tell a joke. kind is 'any' or 'tech' (programming and computer jokes)."""
    tech = kind.lower().strip() == "tech"
    _remember("joke", "tech" if tech else "any")
    if USE_JOKE_API:
        try:
            return await asyncio.to_thread(_joke_from_api, "tech" if tech else "any")
        except Exception:
            pass                             # no internet or API down: use the local lines
    return (_JOKE_TECH if tech else _JOKE_ALL).next()


@tool
async def tell_fact() -> str:
    """Tell an interesting fun fact."""
    _remember("fact")
    if USE_FACT_API:
        try:
            return await asyncio.to_thread(_fact_from_api)
        except Exception:
            pass
    return _FACT.next()


def _clean(text):
    t = text.lower().replace("'", "").replace("\u2019", "")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(?:(?:hey|ok|okay) )?(?:jarvis )?(?:please )?(?:(?:can|could) you )?", "", t)
    return re.sub(r"\s*\bjarvis\b$", "", t).strip()


_TECH_WORDS = "programming|coding|computer|tech|geeky|nerdy"
_JOKE = re.compile(
    rf"(?:(?:tell|say|crack|give|get|make) (?:me |us )?)?(?:a |an |another |one |some |any )?"
    rf"(?:({_TECH_WORDS}|dad|funny|good|new|short) )?jokes?(?: please)?")
_LAUGH = re.compile(r"make me laugh|cheer me up|say something funny|i want to laugh|"
                    r"tell me something funny|make me smile")
_FACT_RE = re.compile(
    r"(?:(?:tell|give|say|share) (?:me |us )?)?(?:a |an |another |one |some )?"
    r"(?:random |fun |cool |interesting |science )*facts?(?: please)?|did you know|"
    r"tell me something (?:interesting|cool|new)|teach me something|"
    r"say something interesting")
_AGAIN = re.compile(r"another|another one|one more|more|tell me another|give me another|again")


def route(text):
    """Return a tool call or a direct reply for jokes, facts and small talk, else None."""
    original = text.lower()
    t = _clean(text)
    if not t:
        return {"tool": "none", "reply": "Yes, I'm listening."} if "jarvis" in original else None

    m = _JOKE.fullmatch(t)
    if m:
        kind = "tech" if (m.group(1) or "") in _TECH_WORDS.split("|") else "any"
        return {"tool": "tell_joke", "args": {"kind": kind}}
    if _LAUGH.fullmatch(t):
        return {"tool": "tell_joke", "args": {"kind": "any"}}
    if _FACT_RE.fullmatch(t):
        return {"tool": "tell_fact", "args": {}}

    if _AGAIN.fullmatch(t) and _last["kind"] and time.time() - _last["at"] < 120:
        if _last["kind"] == "joke":
            return {"tool": "tell_joke", "args": {"kind": _last["arg"]}}
        return {"tool": "tell_fact", "args": {}}

    for pattern, replies in SMALL_TALK:
        if re.fullmatch(pattern, t):
            return {"tool": "none", "reply": random.choice(replies)}
    return None
import random
import re

APPS = ["whatsapp", "youtube", "notepad", "calculator", "chrome", "vs code", "paint", "settings",
        "task manager", "word", "excel", "powerpoint", "github", "gmail", "linkedin", "instagram",
        "snapchat", "facebook", "amazon", "flipkart", "spotify", "telegram", "file explorer",
        "documents", "downloads", "command prompt", "edge", "firefox", "google maps", "drive"]
QUERIES = ["believer", "shape of you", "python tutorial", "arijit singh songs", "kesariya",
           "lofi music", "machine learning course", "cricket highlights", "imagine dragons",
           "tum hi ho", "chaiyya chaiyya", "java tutorial", "ipl match", "badshah", "coldplay",
           "data structures", "latest news", "kabir singh songs", "naruto", "electronics projects"]
CITIES = ["mumbai", "delhi", "bhopal", "indore", "pune", "bangalore", "chennai", "kolkata",
          "hyderabad", "jaipur", "london", "new york", "goa", "lucknow"]
PLACES = ["bhopal railway station", "db mall", "upper lake", "sanchi stupa", "vit bhopal",
          "indore airport", "red fort", "gateway of india", "connaught place", "marine drive"]

SLOTS = {
    "app": APPS, "q": QUERIES, "city": CITIES, "place": PLACES,
    "n": ["5", "10", "15", "20", "30", "45", "60"],
    "pct": ["20", "30", "40", "50", "60", "70", "80", "100"],
    "site": ["google", "amazon", "flipkart", "github", "wikipedia"],
    "OPEN_PRE": ["open", "launch", "start", "kholo", "khol do", "chalu karo", "open karo"],
    "OPEN_POST": ["open kar do", "open karo", "open kardo", "open kr do", "kholo", "khol do", "khol de",
                  "kholiye", "khol dijiye", "chalu karo", "chalu kar do", "shuru karo", "launch karo",
                  "start karo", "open karna", "open kar de"],
    "CLOSE_PRE": ["close", "quit", "exit", "band karo", "kill"],
    "CLOSE_POST": ["band karo", "band kar do", "band kardo", "close kar do", "close karo", "bandh karo",
                   "hata do", "close kr do", "band kar de", "band kijiye", "close kar de"],
    "PLAY_PRE": ["play", "put on", "start playing", "chalao", "bajao", "lagao"],
    "PLAY_POST": ["chalao", "chala do", "bajao", "baja do", "play karo", "play kar do", "laga do",
                  "lagao", "sunao", "suna do", "chalana hai", "play kar de", "lagana"],
    "SEARCH_POST": ["search karo", "search kar do", "dhundo", "dhoondo", "khojo", "google karo",
                    "search kardo", "dhoondh do", "search kar de"],
}
_ENTITY = {"app", "q", "city", "place"}
_ANY = APPS + QUERIES + CITIES + PLACES      # entities get mixed up on purpose: verbs decide, not names

PREFIX = ["", "", "", "okay ", "ok ", "chalo ", "ab ", "acha ", "arre ", "yaar ", "suno ", "please ",
          "jarvis ", "hey jarvis ", "ok chalo ab ", "hi jarvis ", "can you ", "could you ", "jarvis please "]
SUFFIX = ["", "", "", "", " please", " yaar", " mere liye", " jaldi", " na", " ji", " bhai", " ab",
          " abhi", " for me"]

INTENTS = {
    "open_app": ["{OPEN_PRE} {app}", "{app} {OPEN_POST}", "{app} ko {OPEN_POST}", "{app} {OPEN_POST} mere liye",
                 "can you {OPEN_PRE} {app}", "mujhe {app} kholna hai", "{app} chalu karo",
                 "i want to open {app}", "open {app} for me", "{app} open", "{app} ko open karna hai",
                 "{app} kholo na", "{app} app {OPEN_POST}", "{OPEN_PRE} the {app}"],
    "close_app": ["{CLOSE_PRE} {app}", "{app} {CLOSE_POST}", "{app} ko {CLOSE_POST}", "{app} ko band karna hai",
                  "can you close {app}", "close the {app}", "{app} window {CLOSE_POST}",
                  "{app} app {CLOSE_POST}", "i want to close {app}"],
    "switch_window": ["switch to {app}", "{app} par switch karo", "{app} pe jao", "{app} window dikhao",
                      "go to the {app} window", "{app} wali window par jao", "{app} window pe switch karo",
                      "show me the {app} window", "switch to the {app} window"],
    "play_media": ["{PLAY_PRE} {q}", "play the song {q}", "{q} {PLAY_POST}", "{q} gaana {PLAY_POST}",
                   "{q} song {PLAY_POST}", "youtube pe {q} {PLAY_POST}", "{q} ka gaana {PLAY_POST}",
                   "open youtube and play {q}", "mujhe {q} sunna hai", "{q} sunao yaar",
                   "play {q} on youtube", "youtube par {q} lagao", "{q} video chalao"],
    "search_web": ["search {q}", "search for {q}", "google {q}", "{q} search karo", "{q} {SEARCH_POST}",
                   "{q} google pe {SEARCH_POST}", "look up {q}", "{site} pe {q} {SEARCH_POST}",
                   "search {q} on {site}", "{q} ke baare mein google karo", "find {q} on {site}",
                   "{site} par {q} dhundo"],
    "weather": ["weather", "whats the weather", "weather in {city}", "{city} ka mausam kaisa hai",
                "{city} ka weather batao", "aaj ka mausam", "mausam kaisa hai", "aaj mausam kaisa hai",
                "{city} ka temperature kya hai", "temperature kitna hai", "baahar ka mausam batao",
                "is it going to rain", "kya aaj barish hogi", "how is the weather in {city}",
                "{city} mein mausam kaisa hai", "aaj ka mausam batao"],
    "time": ["what time is it", "time kya hua hai", "abhi kitne baje hain", "time batao", "kitne baje hain",
             "tell me the time", "samay kya hua hai", "time kya ho raha hai", "whats the time",
             "abhi kya time hua hai", "current time batao"],
    "date": ["whats the date", "aaj ki date kya hai", "aaj kaun sa din hai", "aaj kya tareekh hai",
             "date batao", "todays date", "what day is it", "aaj ki tareekh batao", "aaj kya date hai"],
    "battery": ["battery kitni hai", "battery batao", "how much battery is left", "battery status",
                "battery kitni bachi hai", "is my laptop charging", "whats my battery",
                "laptop ki battery kitni hai", "charging kitni hai"],
    "screenshot": ["take a screenshot", "screenshot le lo", "screenshot lo", "screen capture karo",
                   "screenshot khicho", "capture the screen", "screenshot le do", "screenshot karo",
                   "ek screenshot lena"],
    "volume_up": ["volume up", "volume badhao", "awaaz badhao", "sound badha do", "volume zyada karo",
                  "increase the volume", "turn up the volume", "volume tez karo", "thoda volume badhao",
                  "awaaz tez karo", "make it louder", "louder", "volume badha do"],
    "volume_down": ["volume down", "volume kam karo", "awaaz kam karo", "volume ghatao",
                    "decrease the volume", "turn down the volume", "volume dheere karo",
                    "awaaz dheeme karo", "make it quieter", "sound kam kar do", "volume kam kar do"],
    "mute": ["mute", "mute karo", "unmute", "awaaz band karo", "sound band karo", "mute kar do",
             "unmute karo", "volume band karo", "sound mute kar do", "mute the sound"],
    "brightness_up": ["brightness up", "brightness badhao", "increase brightness", "screen brighter karo",
                      "roshni badhao", "brightness zyada karo", "make the screen brighter",
                      "brightness badha do", "brightness tez karo"],
    "brightness_down": ["brightness down", "brightness kam karo", "decrease brightness", "dim the screen",
                        "roshni kam karo", "brightness ghatao", "screen dim karo",
                        "make the screen dimmer", "brightness kam kar do"],
    "brightness_set": ["set brightness to {pct} percent", "brightness {pct} percent", "brightness {pct} kar do",
                       "brightness {pct} pe set karo", "brightness {pct} karo", "set brightness {pct}"],
    "bluetooth_on": ["turn on bluetooth", "bluetooth on karo", "bluetooth chalu karo",
                     "bluetooth on kar do", "enable bluetooth", "bluetooth chalu kar do", "bluetooth on"],
    "bluetooth_off": ["turn off bluetooth", "bluetooth off karo", "bluetooth band karo",
                      "disable bluetooth", "bluetooth bandh kar do", "bluetooth off kar do", "bluetooth off"],
    "pause": ["pause", "pause the video", "pause karo", "video roko", "ruko", "gaana roko",
              "video pause kar do", "stop the video", "stop the music", "gaana pause karo", "video rok do",
              "music roko"],
    "resume": ["resume", "play", "continue", "video chalao", "gaana phir se chalao", "video chalu karo",
               "resume karo", "dobara chalao", "play the video", "gaana dobara chalao",
               "video wapas chalao", "continue karo", "unpause"],
    "next": ["next video", "agla video", "agla gaana chalao", "next song", "next one", "skip this",
             "agla chalao", "next karo", "agla wala chalao", "next video chalao", "agla gaana lagao"],
    "previous": ["previous video", "pichla video", "pichla gaana", "previous song",
                 "go to the previous one", "pichla chalao", "previous karo", "pichla wala chalao",
                 "pichla gaana lagao", "go back to the previous video"],
    "forward_n": ["skip {n} seconds", "{n} second aage karo", "{n} seconds forward", "{n} second aage badhao",
                  "forward {n} seconds", "aage {n} second", "{n} sec aage", "skip forward {n} seconds",
                  "{n} second aage chalo"],
    "back_n": ["go back {n} seconds", "{n} second peeche karo", "{n} seconds back", "rewind {n} seconds",
               "peeche {n} second", "{n} sec peeche", "{n} second peeche jao", "go back by {n} seconds"],
    "joke": ["tell me a joke", "joke sunao", "ek joke sunao", "make me laugh", "hasao", "chutkula sunao",
             "koi joke batao", "say something funny", "programming joke sunao", "ek mazedaar joke batao"],
    "fact": ["tell me a fun fact", "ek fact batao", "fun fact sunao", "koi interesting baat batao",
             "did you know", "kuch interesting batao", "tell me something interesting",
             "ek interesting fact sunao"],
    "greeting": ["hello", "hi", "hey", "namaste", "hi jarvis", "hello jarvis", "good morning",
                 "suprabhat", "namaskar", "good evening", "good afternoon", "hello there", "salaam"],
    "how_are_you": ["how are you", "kaise ho", "kya haal hai", "aap kaise hain", "kya haal chaal hai",
                    "what are you doing", "kya kar rahe ho", "kya chal raha hai", "whats up",
                    "how is it going", "sab theek hai", "aap kya kar rahe hain"],
    "who_are_you": ["who are you", "tum kaun ho", "aap kaun hain", "aapka naam kya hai", "what is your name",
                    "tumhara naam kya hai", "introduce yourself", "apne baare mein batao",
                    "tell me about yourself"],
    "thanks": ["thank you", "thanks", "shukriya", "dhanyavaad", "bahut shukriya", "thanks jarvis",
               "thank you so much", "dhanyawad", "thanks a lot"],
    "bye": ["bye", "goodbye", "alvida", "see you later", "phir milte hain", "good night", "shubh ratri",
            "bye bye", "chalo bye", "talk to you later"],
    "directions": ["directions to {place}", "{place} ka rasta batao", "{place} kaise jaana hai",
                   "how do i get to {place}", "navigate to {place}", "{place} ka route dikhao",
                   "take me to {place}", "{place} jaana hai", "route to {place}"],
    "where_is": ["where is {place}", "{place} kahan hai", "show {place} on maps", "{place} map pe dikhao",
                 "{place} ka location batao", "locate {place}"],
    "shutdown": ["shut down the computer", "computer band karo", "pc shutdown karo", "laptop band kar do",
                 "turn off the pc", "system shutdown karo", "shutdown the laptop",
                 "computer shutdown karo", "pc band karo"],
    "restart": ["restart the computer", "computer restart karo", "pc reboot karo", "laptop restart kar do",
                "reboot the pc", "restart the laptop", "pc restart karo"],
    "screen_qa": [
        "what is written on my screen", "whats on my screen", "read my screen",
        "look at my screen", "check my screen", "explain what is on my screen",
        "explain the code on my screen", "what error is on my screen",
        "explain this error", "what does this error mean", "summarize this webpage",
        "explain this webpage", "read this document", "summarize this document",
        "what does this message mean", "describe what im looking at",
        "what am i looking at", "explain the text on my screen",
        "meri screen par kya likha hai", "screen par kya hai", "screen dekho",
        "yeh error samjhao", "yeh code samjhao", "yeh page summarize karo",
    ],
    "other": ["what is the capital of {city}", "who is {q}", "tell me about {city}", "explain machine learning",
              "what is the meaning of life", "{city} mein december mein kahan ghoomna chahiye",
              "which place should i visit this month", "is mahine kahan ghoomne jana chahiye",
              "what do you think about cricket", "mujhe neend aa rahi hai", "kya tum mere dost ho",
              "mera mood theek nahi hai", "kal exam hai", "mujhe kuch samajh nahi aa raha", "hmm okay",
              "uh", "yes", "no", "haan", "nahi", "ok", "theek hai", "kuch nahi", "never mind", "what",
              "kya", "repeat that", "phir se bolo", "aur batao", "write me a poem", "give me advice",
              "how do i learn python", "python kaise seekhein", "why is the sky blue",
              "aasman neela kyun hota hai", "who won the match", "kal ka match kaun jeeta",
              "i am bored", "mujhe bore ho raha hai", "tell me a story", "ek kahani sunao",
              "what should i eat today", "aaj kya khana chahiye", "{q} ke baare mein batao"],
}


def norm(text):
    t = text.lower().replace("'", "").replace("\u2019", "")
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def _fill(template, rng):
    def pick(m):
        name = m.group(1)
        if name in _ENTITY and rng.random() < 0.2:
            return rng.choice(_ANY)
        return rng.choice(SLOTS[name])
    return re.sub(r"\{(\w+)\}", pick, template)


def _augment(text, rng):
    text = rng.choice(PREFIX) + text + rng.choice(SUFFIX)
    words = text.split()
    if words and rng.random() < 0.35:                  # one random typo in one word
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) >= 4:
            j = rng.randrange(len(w) - 1)
            op = rng.choice(("drop", "dup", "swap", "sub"))
            if op == "drop":
                w = w[:j] + w[j + 1:]
            elif op == "dup":
                w = w[:j + 1] + w[j] + w[j + 1:]
            elif op == "swap":
                w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            else:
                w = w[:j] + rng.choice("aeiou") + w[j + 1:]
            words[i] = w
    return " ".join(words)


def build_dataset(n_per_intent=250, seed=1):
    rng = random.Random(seed)
    X, y = [], []
    for label, templates in INTENTS.items():
        for _ in range(n_per_intent):
            X.append(norm(_augment(_fill(rng.choice(templates), rng), rng)))
            y.append(label)
    return X, y

ENGLISH_ONLY = True
_HINDI = set("""kar karo kare kardo kijiye kholo khol kholiye kholna band bandh chalao chala chalu shuru
lagao laga lagana bajao baja sunao suna sunna batao bata bataiye dikhao dikha badhao badha ghatao
zyada tez dheere dheeme roko rok ruko ruk aage peeche agla pichla mujhe mere mera meri liye yaar bhai
haan han nahi nahin kaise kaisa kaisi kya kahan kaun aap aapka tum tumhara hai hain aaj mausam awaaz
awaz roshni gaana gana ek ke ka ki ko pe mein toh na ab abhi jaldi ji dobara phir wapas hasao
chutkula namaste namaskar suprabhat salaam shukriya dhanyavaad dhanyawad alvida pranam ratri
barish baahar jaana jao jana ghoomna ghoomne kahani neend kal rahe raha rahi""".split())


def _hindi(s):
    return bool(set(norm(s).split()) & _HINDI)


if ENGLISH_ONLY:
    for _k in list(INTENTS):
        INTENTS[_k] = [t for t in INTENTS[_k] if not _hindi(t)]
    for _k in ("OPEN_PRE", "OPEN_POST", "CLOSE_PRE", "CLOSE_POST", "PLAY_PRE", "PLAY_POST", "SEARCH_POST"):
        SLOTS[_k] = [v for v in SLOTS[_k] if not _hindi(v)]
    PREFIX[:] = [p for p in PREFIX if not _hindi(p)]
    SUFFIX[:] = [s for s in SUFFIX if not _hindi(s)]
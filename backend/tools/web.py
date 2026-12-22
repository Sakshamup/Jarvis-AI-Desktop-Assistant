import re
import webbrowser
from urllib.parse import quote_plus

from langchain_core.tools import tool

SITES = {
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "drive": "https://drive.google.com",
    "googledrive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "maps": "https://maps.google.com",
    "googlemaps": "https://maps.google.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "huggingface": "https://huggingface.co",
    "kaggle": "https://www.kaggle.com",
    "leetcode": "https://leetcode.com",
    "stackoverflow": "https://stackoverflow.com",
    "linkedin": "https://www.linkedin.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "whatsapp": "https://web.whatsapp.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "amazon": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "netflix": "https://www.netflix.com",
    "spotify": "https://open.spotify.com",
    "notion": "https://www.notion.so",
    "whatsup": "https://web.whatsapp.com",
    "snapchat": "https://web.snapchat.com",
    "snapchatweb": "https://web.snapchat.com",
    "snap": "https://web.snapchat.com",
}
# name -> (display name, URL template)
SEARCH_SITES = {
    "amazon": ("Amazon", "https://www.amazon.in/s?k={q}"),
    "flipkart": ("Flipkart", "https://www.flipkart.com/search?q={q}"),
    "github": ("GitHub", "https://github.com/search?q={q}"),
    "wikipedia": ("Wikipedia", "https://en.wikipedia.org/w/index.php?search={q}"),
    "stackoverflow": ("Stack Overflow", "https://stackoverflow.com/search?q={q}"),
    "googleimages": ("Google Images", "https://www.google.com/search?tbm=isch&q={q}"),
    "huggingface": ("Hugging Face", "https://huggingface.co/models?search={q}"),
    "reddit": ("Reddit", "https://www.reddit.com/search/?q={q}"),
    "kaggle": ("Kaggle", "https://www.kaggle.com/search?q={q}"),
    "leetcode": ("LeetCode", "https://leetcode.com/problemset/?search={q}"),
}

_SEARCH_ALIASES = {
    "images": "googleimages", "image": "googleimages", "pictures": "googleimages",
    "photos": "googleimages", "wiki": "wikipedia", "hf": "huggingface",
}


def resolve_search_site(name: str):
    """Return (display name, URL template) for a site we can search, else None."""
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    key = _SEARCH_ALIASES.get(key, key)
    return SEARCH_SITES.get(key)


@tool
async def search_site(site: str, query: str) -> str:
    """Search a specific site (amazon, flipkart, github, wikipedia,
    stackoverflow, google images, hugging face, reddit, kaggle, leetcode)
    for the query, in the user's browser."""
    found = resolve_search_site(site)
    query = query.strip()
    if not found:
        return f"I can't search {site} yet."
    if not query:
        return f"What should I search for on {found[0]}?"
    webbrowser.open(found[1].format(q=quote_plus(query)))
    return f"Searching {found[0]} for {query}."
_DOMAIN = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}(/\S*)?")


def resolve_site(name: str):
    """Return a URL for a known site name or a domain like 'github.com', else None."""
    n = name.lower().strip().strip(".,!?")
    if _DOMAIN.fullmatch(n):
        return "https://" + n
    key = re.sub(r"[^a-z0-9]", "", re.sub(r"\b(dot com|website|site)\b", "", n))
    return SITES.get(key)


def _google_url(query: str) -> str:
    return f"https://www.google.com/search?q={quote_plus(query)}"


@tool
async def open_website(name: str) -> str:
    """Open a website in the user's browser. name is a site name like
    'github' or a domain like 'github.com'. Not for YouTube videos."""
    name = name.strip()
    url = resolve_site(name)
    if url:
        webbrowser.open(url)
        return f"Opening {name}."
    webbrowser.open(_google_url(name))
    return f"I don't know that site, so I searched Google for {name}."


@tool
async def google_search(query: str) -> str:
    """Search Google for the query in the user's browser."""
    query = query.strip()
    if not query:
        return "What should I search for?"
    webbrowser.open(_google_url(query))
    return f"Searching Google for {query}."
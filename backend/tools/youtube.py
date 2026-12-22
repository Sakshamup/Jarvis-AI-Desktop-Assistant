import asyncio

import yt_dlp
from langchain_core.tools import tool
from playwright.async_api import async_playwright

_pw = None
_browser = None
_page = None
_results = []          # last search results (up to 10)
_lock = asyncio.Lock()  # one action at a time
_index = None          # position of the playing video in _results

async def _get_page():
    """Reuse one visible browser window across requests."""
    global _pw, _browser, _page
    if _page is None or _page.is_closed():
        if _pw is None:
            _pw = await async_playwright().start()
        if _browser is None or not _browser.is_connected():
            _browser = await _pw.chromium.launch(headless=False)
        _page = await _browser.new_page()
    return _page


async def _goto(page, url):
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=60000)
    except Exception:
        await page.goto(url, wait_until="commit", timeout=60000)


def _search_sync(query):
    opts = {"quiet": True, "no_warnings": True,
            "extract_flat": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch15:{query}", download=False)
    out = []
    for e in info.get("entries") or []:
        if not e:
            continue
        vid = e.get("id")
        url = e.get("url") or ""
        dur = e.get("duration")
        if not vid or "/shorts/" in url or (dur is not None and dur <= 60):
            continue                                  # skip Shorts
        out.append({
            "id": vid,
            "title": e.get("title") or "Untitled",
            "channel": e.get("channel") or e.get("uploader") or "",
        })
        if len(out) == 10:
            break
    return out


async def _search(query):
    global _results, _index
    _results = await asyncio.to_thread(_search_sync, query)
    _index = None
    for i, r in enumerate(_results[:6], 1):
        print(f"[JARVIS] #{i} {r['title'][:60]!r} | {r['channel']!r}")
    return _results


async def _play(item, index=None):
    global _index
    page = await _get_page()
    await _goto(page, f"https://www.youtube.com/watch?v={item['id']}")
    _index = index
    return f"Playing: {item['title']}"


@tool
async def open_youtube() -> str:
    """Open the YouTube homepage. Only use this when the user wants YouTube
    opened without playing anything."""
    async with _lock:
        try:
            page = await _get_page()
            await _goto(page, "https://www.youtube.com")
            return "Opened YouTube."
        except Exception as e:
            return f"Couldn't open YouTube: {type(e).__name__}"


@tool
async def search_youtube(query: str) -> str:
    """Search YouTube and read out the top 5 videos so the user can pick one
    by number. Use this when the user asks to play something without saying
    which result number."""
    async with _lock:
        try:
            results = await _search(query.strip())
            if not results:
                return f"I couldn't find any videos for {query}."
            lines = []
            for i, r in enumerate(results[:5], 1):
                by = f" by {r['channel']}" if r["channel"] else ""
                lines.append(f"{i}. {r['title'][:70]}{by}.")
            return f"Top results for {query}. " + " ".join(lines) + " Which number should I play?"
        except Exception as e:
            return f"Couldn't search YouTube: {type(e).__name__}"


@tool
async def play_youtube_video(query: str = "", position: int = 1) -> str:
    """Play the Nth video (1 = first, 2 = second...). If query is given,
    search it first; if query is empty, play from the last search results."""
    async with _lock:
        try:
            position = max(position, 1)
            if query.strip():
                await _search(query.strip())
            if not _results:
                return "Tell me what to search for first."
            if position > len(_results):
                return f"I only have {len(_results)} results."
            return await _play(_results[position - 1], position - 1)
        except Exception as e:
            return f"Couldn't play that video: {type(e).__name__}"

async def _step(delta):
    if _index is None or not _results:
        return "Play something from a search first."
    new = _index + delta
    if new < 0:
        return "That's already the first result."
    if new >= len(_results):
        return "That was the last result."
    return await _play(_results[new], new)


@tool
async def control_youtube(action: str, seconds: int = 10) -> str:
    """Control the YouTube video that is playing. action is one of: pause,
    resume, forward, back, next, previous. seconds is only used for forward
    and back."""
    async with _lock:
        try:
            if action in ("next", "previous"):
                return await _step(1 if action == "next" else -1)
            if _page is None or _page.is_closed():
                return "Nothing is playing right now."

            if action == "pause":
                ok = await _page.evaluate(
                    "() => { const v = document.querySelector('video');"
                    " if (!v) return false; v.pause(); return true; }")
                return "Paused." if ok else "I can't find a video."

            if action == "resume":
                paused = await _page.evaluate(
                    "() => { const v = document.querySelector('video');"
                    " return v ? v.paused : null; }")
                if paused is None:
                    return "I can't find a video."
                if paused:
                    await _page.click(".ytp-play-button", timeout=3000)
                return "Playing."

            if action in ("forward", "back"):
                seconds = max(int(seconds), 1)
                delta = seconds if action == "forward" else -seconds
                ok = await _page.evaluate(
                    "(d) => { const v = document.querySelector('video');"
                    " if (!v) return false;"
                    " const end = isFinite(v.duration) ? v.duration : Infinity;"
                    " v.currentTime = Math.max(0, Math.min(end - 0.5, v.currentTime + d));"
                    " return true; }", delta)
                if not ok:
                    return "I can't find a video."
                return (f"Skipped forward {seconds} seconds." if action == "forward"
                        else f"Went back {seconds} seconds.")

            return "I can't do that yet."
        except Exception as e:
            return f"Couldn't do that: {type(e).__name__}"
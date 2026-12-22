import asyncio
import json
import urllib.parse
import urllib.request
from datetime import datetime

from langchain_core.tools import tool

DEFAULT_CITY = "Bhopal"     # used when you don't name a city

WEATHER_CODES = {
    0: "clear skies", 1: "mostly clear skies", 2: "partly cloudy skies",
    3: "overcast skies", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light rain showers", 81: "rain showers", 82: "heavy rain showers",
    85: "snow showers", 86: "heavy snow showers",
    95: "a thunderstorm", 96: "a thunderstorm with hail", 99: "a heavy thunderstorm with hail",
}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Jarvis/1.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


def _weather_sync(city: str) -> str:
    geo = _get_json("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
        {"name": city, "count": 1, "language": "en", "format": "json"}))
    results = geo.get("results")
    if not results:
        return f"I couldn't find a place called {city}."
    p = results[0]
    wx = _get_json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto",
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "weather_code,wind_speed_10m",
    }))
    c = wx["current"]
    desc = WEATHER_CODES.get(c.get("weather_code"), "unclear conditions")
    return (f"In {p['name']} it's {round(c['temperature_2m'])} degrees Celsius with {desc}. "
            f"It feels like {round(c['apparent_temperature'])}, humidity is "
            f"{round(c['relative_humidity_2m'])} percent, and the wind is "
            f"{round(c['wind_speed_10m'])} kilometres per hour.")


@tool
async def get_time() -> str:
    """Tell the current time."""
    return "It's " + datetime.now().strftime("%I:%M %p").lstrip("0") + "."


@tool
async def get_date() -> str:
    """Tell today's date and day of the week."""
    now = datetime.now()
    return f"Today is {now.strftime('%A')}, {now.day} {now.strftime('%B %Y')}."


@tool
async def get_weather(city: str = "") -> str:
    """Tell the current weather for a city. Empty city means the default city."""
    city = city.strip() or DEFAULT_CITY
    try:
        return await asyncio.to_thread(_weather_sync, city)
    except Exception:
        return "I couldn't get the weather right now. Please check your internet."
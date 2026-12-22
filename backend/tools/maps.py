import webbrowser
from urllib.parse import quote_plus

from langchain_core.tools import tool

MODES = {"driving", "walking", "transit", "bicycling"}


@tool
async def maps_search(query: str) -> str:
    """Show a place or a search (like 'restaurants near me') on Google Maps
    in the user's browser."""
    query = query.strip()
    if not query:
        return "What place should I look up?"
    webbrowser.open(f"https://www.google.com/maps/search/?api=1&query={quote_plus(query)}")
    return f"Showing {query} on Google Maps."


@tool
async def maps_directions(destination: str, origin: str = "", mode: str = "") -> str:
    """Show directions on Google Maps. origin empty means the user's current
    location. mode is optional: driving, walking, transit or bicycling."""
    destination, origin = destination.strip(), origin.strip()
    if not destination:
        return "Where do you want to go?"
    url = f"https://www.google.com/maps/dir/?api=1&destination={quote_plus(destination)}"
    if origin:
        url += f"&origin={quote_plus(origin)}"
    if mode in MODES:
        url += f"&travelmode={mode}"
    webbrowser.open(url)
    if origin:
        return f"Getting directions from {origin} to {destination}."
    return f"Getting directions to {destination}."
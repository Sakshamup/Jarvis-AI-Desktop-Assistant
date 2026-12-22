from .youtube import open_youtube, play_youtube_video, search_youtube, control_youtube
from .web import open_website, google_search, search_site
from .maps import maps_search, maps_directions
from .info import get_time, get_date, get_weather
from .chat import tell_joke, tell_fact
from .mathtools import calculate, convert_units
ALL_TOOLS = [open_youtube, play_youtube_video, search_youtube, control_youtube,
             open_website, google_search, search_site, maps_search, maps_directions,
             get_time, get_date, get_weather, tell_joke, tell_fact, calculate, convert_units]
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
# Copy the exact model ID from the OpenRouter model page
MODEL = os.getenv("JARVIS_MODEL", "nvidia/nemotron-3.5-lightning:free")

SYSTEM_PROMPT = (
    "You are Jarvis, a friendly voice assistant. Keep replies short and "
    "conversational, since they are spoken aloud. Use tools when the user "
    "asks you to perform a task."
    " Call only one tool at a time. To play a YouTube video, use play_youtube_video alone."
)
import os
import requests

API_KEY = os.getenv("OPEN_WEATHER_MAP_API")
CITY = os.getenv("WEATHER_CITY", "Trondheim")

WEATHER_KEYWORDS = [
    "weather",
    "temperature",
    "forecast",
    "rain",
    "sunny",
    "snow",
]

TRIGGER_PHRASES = tuple(WEATHER_KEYWORDS)
CAPABILITY_TAGS = ("read_only",)
PRIORITY = 90


def trigger_phrases():
    return TRIGGER_PHRASES


def capability_tags():
    return CAPABILITY_TAGS


def priority():
    return PRIORITY


def can_handle(text):
    lower = text.lower()
    return any(keyword in lower for keyword in WEATHER_KEYWORDS)


def get_weather():
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={CITY}&appid={API_KEY}&units=metric"
        data = requests.get(url, timeout=5).json()
        temp = data["main"]["temp"]
        feels = data["main"]["feels_like"]
        desc = data["weather"][0]["description"]
        wind = data["wind"]["speed"]
        humidity = data["main"]["humidity"]
        return (
            f"Weather in {CITY}: {desc}, {temp:.0f}°C (feels like {feels:.0f}°C), "
            f"wind {wind} m/s, humidity {humidity}%"
        )
    except Exception as e:
        print(f"⚠️ Weather fetch failed: {e}")
        return ""

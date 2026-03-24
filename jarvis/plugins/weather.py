import os
import requests

API_KEY = os.getenv("OPEN_WEATHER_MAP_API")
CITY = os.getenv("WEATHER_CITY", "Trondheim")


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

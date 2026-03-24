# JARVIS

A voice-controlled AI assistant powered by Ollama, with support for smart home control, weather, news, web search, and Google Calendar.

## Features

- **Voice interaction** — Whisper for speech-to-text, Kokoro for text-to-speech
- **Text mode** — Toggle `TEXT_MODE` in `jarvis/main.py` for typed input (voice output still works)
- **Morning greeting** — Weather, date, and optional news briefing
- **Philips Hue lights** — Control lights by voice (on/off, brightness, colors)
- **Weather** — Current conditions via OpenWeatherMap
- **Web search** — DuckDuckGo search for real-time answers
- **Google Calendar** — Read schedule (today/week/tomorrow), add events by voice
- **News** — Latest headlines via DuckDuckGo News
- **System monitor** — CPU, RAM, disk usage, and uptime
- **Intent classification** — Uses a fast LLM to route commands to the right plugin

## Project Structure

```
JARVIS/
├── run.py                  # Entry point
├── jarvis/
│   ├── __init__.py
│   ├── main.py             # Main loop and conversation logic
│   ├── audio.py            # Recording, transcription, and TTS
│   └── plugins/
│       ├── __init__.py
│       ├── calendar.py     # Google Calendar integration
│       ├── lights.py       # Philips Hue control
│       ├── search.py       # Web search, news, and time
│       ├── system.py       # System monitor (CPU, RAM, disk)
│       └── weather.py      # OpenWeatherMap
├── voices/                 # Kokoro TTS voice models
├── tests/
│   └── test_voice.py       # TTS test script
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

1. **Clone and install dependencies:**
   ```bash
   git clone <repo-url>
   cd JARVIS
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your API keys:
   - `OLLAMA_MODEL` — Ollama model for conversation (default: `fotiecodes/jarvis`)
   - `INTENT_MODEL` — Smaller model for intent classification (default: `llama3.2:1b`)
   - `HUE_BRIDGE_IP` — Your Philips Hue bridge IP
   - `OPEN_WEATHER_MAP_API` — [OpenWeatherMap](https://openweathermap.org/api) API key
   - `WEATHER_CITY` — Your city for weather
   - `TIMEZONE` — Your IANA timezone (default: `Europe/Oslo`)

3. **Google Calendar (optional):**
   - Create a project in [Google Cloud Console](https://console.cloud.google.com)
   - Enable the Google Calendar API
   - Create OAuth 2.0 credentials (Desktop app)
   - Download `credentials.json` to the project root
   - First run will open a browser for authorization

4. **Voice models:**
   - Download [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx) voice files
   - Place `kokoro-v1.0.onnx` and `voices-v1.0.bin` in the `voices/` directory
   - These files are not included in the repo due to their size

5. **Ollama:**
   - Install [Ollama](https://ollama.com) and pull both models:
     ```bash
     ollama pull fotiecodes/jarvis
     ollama pull llama3.2:1b
     ```

## Usage

```bash
python run.py
```

In text mode, type your messages. In voice mode, speak and pause to finish.

### Example commands
- "Good morning" — Get a greeting with weather and optional news
- "Turn on the lights" — Control Hue lights
- "What's the weather like?" — Current weather
- "What's on my calendar?" — Today's schedule
- "What's my week look like?" — Full week calendar
- "Add a meeting with Erik tomorrow at 2pm" — Create calendar event
- "How's my PC doing?" — System status
- "Search for the latest on..." — Web search

## Future Plans

- [ ] **Fish.audio TTS** — Replace Kokoro with Fish.audio for a more realistic JARVIS voice
- [ ] **Spotify control** — Play, pause, skip music by voice
- [ ] **Web dashboard** — Browser-based UI for chat history, settings, and status monitoring

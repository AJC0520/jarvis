import whisper
import ollama
import pyaudio
import wave
import tempfile
import os
import asyncio
import struct
import math
from datetime import datetime
from dotenv import load_dotenv
from kokoro_onnx import Kokoro
import sounddevice as sd
from ddgs import DDGS
from phue import Bridge

load_dotenv()

# CONFIG
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "fotiecodes/jarvis")
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 350   # RMS amplitude below which counts as silence
SILENCE_DURATION = 1.5    # seconds of silence before stopping
BASE_DIR = os.path.dirname(__file__)
kokoro = Kokoro(os.path.join(BASE_DIR, "voices", "kokoro-v1.0.onnx"), os.path.join(BASE_DIR, "voices", "voices-v1.0.bin"))
HUE_BRIDGE_IP = os.getenv("HUE_BRIDGE_IP")
hue = Bridge(HUE_BRIDGE_IP)

SEARCH_KEYWORDS = ["search", "look up", "google", "what is", "who is", "when is", "where is",
                    "latest", "current", "today", "news", "weather", "price", "how much",
                    "what happened", "tell me about", "find out", "what are"]

SYSTEM_PROMPT = """You are JARVIS, a helpful AI assistant.
Keep responses short and conversational — you are speaking out loud, not writing.
No bullet points, no markdown, just natural speech. Use "Sir" when speaking to me.
When web search results are provided, use them to give an informed, up-to-date answer."""

whisper_model = whisper.load_model("base")
conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

def rms(data):
    samples = struct.unpack(f"<{len(data)//2}h", data)
    return math.sqrt(sum(s * s for s in samples) / len(samples))

def record_audio():
    print("🎤 Listening... (speak, then pause to finish)")
    chunk = 1024
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1,
                    rate=SAMPLE_RATE, input=True,
                    frames_per_buffer=chunk)
    frames = []
    silent_chunks = 0
    silence_limit = int(SILENCE_DURATION * SAMPLE_RATE / chunk)
    started = False

    while True:
        data = stream.read(chunk)
        frames.append(data)
        level = rms(data)
        print(f"\r  Noise level: {level:.0f} (threshold: {SILENCE_THRESHOLD})", end="", flush=True)

        if level >= SILENCE_THRESHOLD:
            started = True
            silent_chunks = 0
        elif started:
            silent_chunks += 1
            if silent_chunks >= silence_limit:
                break

    stream.stop_stream()
    stream.close()
    p.terminate()

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wf = wave.open(tmp.name, 'wb')
    wf.setnchannels(1)
    wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
    wf.setframerate(SAMPLE_RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    return tmp.name

def transcribe(audio_path):
    result = whisper_model.transcribe(audio_path)
    os.unlink(audio_path)
    return result["text"].strip()

TIME_KEYWORDS = ["time", "date", "what day", "what month", "what year", "clock"]
LIGHT_KEYWORDS = ["light", "lights", "lamp", "lamps", "bright", "dim", "turn on", "turn off"]

HUE_COLORS = {
    "red": (0, 254), "green": (25500, 254), "blue": (46920, 254),
    "yellow": (10920, 254), "orange": (6000, 254), "purple": (48000, 254),
    "pink": (56100, 254), "white": (14000, 254), "warm": (8000, 254),
    "cool": (34000, 254),
}

def needs_time(text):
    lower = text.lower()
    return any(kw in lower for kw in TIME_KEYWORDS)

def needs_lights(text):
    lower = text.lower()
    return any(kw in lower for kw in LIGHT_KEYWORDS)

def pick_lights(text, light_names):
    """Ask the LLM which lights the user is referring to."""
    prompt = f"""The user said: "{text}"
Available lights: {light_names}
Which lights is the user referring to? Reply with ONLY the light names from the list, comma-separated. If they mean all lights, reply with "all"."""
    response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
    reply = response["message"]["content"].strip().lower()
    print(f"💡 LLM picked: {reply}")
    if "all" in reply:
        return light_names
    return [name for name in light_names if name.lower() in reply]

def parse_light_command(text, light_names):
    """Ask the LLM to parse the full command into structured actions."""
    colors = list(HUE_COLORS.keys())
    prompt = f"""The user said: "{text}"
Available lights: {light_names}
Available colors: {colors}

IMPORTANT: Only perform EXACTLY what the user asked for. Do NOT add extra actions for lights the user did not mention. If the user says "turn off the sofa light", only turn off that one light. Do not touch any other lights.

Parse this into a JSON list of actions. Each action has:
- "light": exact light name from the list (or "all" ONLY if the user said all lights)
- "action": one of "on", "off", "dim", "bright", "color", "brightness"
- "value": color name or brightness percentage (only if applicable, otherwise "")

Reply with ONLY the JSON array, nothing else. Example:
[{{"light": "gulv sofa", "action": "off", "value": ""}}]"""
    response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
    reply = response["message"]["content"].strip()
    import json, re
    match = re.search(r'\[.*\]', reply, re.DOTALL)
    if match:
        raw = match.group()
        # Fix common LLM JSON issues: single quotes, trailing commas
        raw = raw.replace("'", '"')
        raw = re.sub(r',\s*([}\]])', r'\1', raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            print(f"⚠️ Failed to parse LLM response: {raw}")
    return []

def handle_lights(text):
    lights = hue.get_light_objects('name')
    light_names = list(lights.keys())
    print(f"💡 Available lights: {light_names}")

    actions = parse_light_command(text, light_names)
    print(f"💡 Actions: {actions}")
    result_parts = []

    for act in actions:
        target = act.get("light", "all")
        action = act.get("action", "")
        value = act.get("value", "")

        targets = light_names if target == "all" else [n for n in light_names if n.lower() == target.lower()]

        for name in targets:
            light = lights[name]

            if action == "off":
                light.on = False
                result_parts.append(f"Turned off {name}")
            elif action == "on":
                light.on = True
                result_parts.append(f"Turned on {name}")
            elif action == "dim":
                light.on = True
                light.brightness = 64
                result_parts.append(f"Dimmed {name}")
            elif action == "bright":
                light.on = True
                light.brightness = 254
                result_parts.append(f"Set {name} to full brightness")
            elif action == "brightness":
                pct = min(100, max(0, int(value)))
                light.on = True
                light.brightness = int(pct * 254 / 100)
                result_parts.append(f"Set {name} to {pct}%")
            elif action == "color" and value in HUE_COLORS:
                hue_val, sat = HUE_COLORS[value]
                light.on = True
                light.hue = hue_val
                light.saturation = sat
                result_parts.append(f"Set {name} to {value}")

    action = "; ".join(result_parts) if result_parts else "No action taken"
    print(f"💡 {action}")
    return action

def needs_search(text):
    lower = text.lower()
    return any(kw in lower for kw in SEARCH_KEYWORDS)

def web_search(query, max_results=5):
    print(f"🔍 Searching: {query}")
    try:
        results = DDGS().text(query, max_results=max_results)
        formatted = "\n".join(f"- {r['title']} ({r['href']}): {r['body']}" for r in results)
        print(f"📄 Results:\n{formatted}")
        return formatted
    except Exception as e:
        print(f"⚠️ Search failed: {e}")
        return ""

def ask_ollama(user_input):
    if needs_lights(user_input):
        action = handle_lights(user_input)
        user_input = f"{user_input}\n\n[Light action performed: {action}. Confirm briefly what you did.]"
    elif needs_search(user_input):
        search_results = web_search(user_input)
        if search_results:
            user_input = f"{user_input}\n\nUse the following web search results to give a specific, factual answer. Do not say 'check the website' — extract the answer from the results:\n{search_results}"
    elif needs_time(user_input):
        now = datetime.now().strftime("%B %d, %Y %I:%M %p")
        user_input = f"{user_input}\n\n[Current date and time: {now}]"
    conversation.append({"role": "user", "content": user_input})
    response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)
    reply = response["message"]["content"]
    conversation.append({"role": "assistant", "content": reply})
    return reply

async def speak(text):
    print(f"🤖 JARVIS: {text}")
    stream = kokoro.create_stream(
        text,
        voice="bm_george",
        speed=1.0,
        lang="en-us",
    )
    async for samples, sample_rate in stream:
        sd.play(samples, sample_rate)
        sd.wait()

# Main loop
print("JARVIS is ready. Speak at any time, Ctrl+C to quit.")
while True:
    audio = record_audio()
    text = transcribe(audio)
    print(f"🗣 You: {text}")
    if not text:
        continue
    reply = ask_ollama(text)
    asyncio.run(speak(reply))
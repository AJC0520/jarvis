import os
import json
import asyncio
import re
import threading
from datetime import datetime, timedelta
import ollama
from dotenv import load_dotenv

load_dotenv()

from jarvis.audio import record_audio, transcribe, speak, stop_speaking, is_speaking
from jarvis.plugin_registry import PLUGIN_REGISTRY
from jarvis.plugins.lights import handle_lights
from jarvis.plugins.search import web_search, get_current_time, fetch_news
from jarvis.plugins.weather import get_weather
from jarvis.plugins.calendar import get_events, add_event, get_events_data
from jarvis.plugins.system import get_system_status
from jarvis.plugins.vision import see

TEXT_MODE = False  # Set to True to type input, False to use voice

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "fotiecodes/jarvis")

SYSTEM_PROMPT = """You are JARVIS, a helpful AI assistant.
Keep responses short and conversational — you are speaking out loud, not writing.
No bullet points, no markdown, just natural speech. Use "Sir" when speaking to me.
When web search results are provided, use them to give an informed, up-to-date answer."""

conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
MAX_CONVERSATION_MESSAGES = int(os.getenv("MAX_CONVERSATION_MESSAGES", "30"))

INTENTS = {
    "greeting": "A greeting or hello directed at Jarvis (e.g. hello jarvis, hey jarvis, good morning)",
    "weather": "Asking about weather, temperature, or forecast",
    "news": "Asking for latest headlines, current news, or today's news",
    "travel_plan": "Planning when to leave for airport or a travel connection based on event timing",
    "lights": "Controlling lights, lamps, brightness, or colors (NOT flights)",
    "calendar_read": "Checking schedule, calendar, agenda, or upcoming events",
    "calendar_add": "Adding, creating, or scheduling a new event or meeting",
    "vision": "Asking to look at, see, identify, or recognize something via webcam/camera, asking what i am holding",
    "system": "Asking about PC status, CPU, RAM, memory, or disk usage",
    "time": "Asking what time or date it is",
    "search": "Asking a general knowledge question or requesting a web search",
    "chat": "General conversation that doesn't need any specific tool",
}


INTENT_MODEL = os.getenv("INTENT_MODEL")
WAKE_WORD = os.getenv("WAKE_WORD", "jarvis").strip().lower()


def _contains_wake_word(text):
    return bool(re.search(rf"\b{re.escape(WAKE_WORD)}\b", text.lower()))


def _strip_wake_word(text):
    stripped = re.sub(rf"\b{re.escape(WAKE_WORD)}\b", "", text, flags=re.IGNORECASE)
    stripped = re.sub(r"\s+", " ", stripped).strip(" ,.-")
    return stripped.strip()


def _start_speaking_background(reply):
    stop_speaking()
    thread = threading.Thread(target=lambda: asyncio.run(speak(reply)), daemon=True)
    thread.start()
    return thread


def _trim_conversation_history():
    # Keep the system prompt and the most recent user/assistant messages.
    if len(conversation) <= MAX_CONVERSATION_MESSAGES + 1:
        return
    del conversation[1:len(conversation) - MAX_CONVERSATION_MESSAGES]


def add_to_conversation(role, content):
    conversation.append({"role": role, "content": content})
    _trim_conversation_history()


def _time_relative_greeting():
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    if 17 <= hour < 23:
        return "Good evening"
    return "Good night"


def should_offer_morning_brief(text):
    lower = text.lower()
    hour = datetime.now().hour
    return "good morning" in lower and 5 <= hour < 12


def is_explicit_greeting(text):
    lower = text.lower().strip()
    greeting_patterns = [
        r"\bhello\b",
        r"\bhi\b",
        r"\bhey\b",
        r"\bgood\s+morning\b",
        r"\bgood\s+afternoon\b",
        r"\bgood\s+evening\b",
        r"\bwake\s+up\b",
    ]
    has_greeting_word = any(re.search(pattern, lower) for pattern in greeting_patterns)
    addresses_jarvis = "jarvis" in lower
    return has_greeting_word and (addresses_jarvis or len(lower.split()) <= 4)


def _strip_leading_salutation(text):
    patterns = [
        r"^\s*good\s+morning\s*,?\s*(sir\.?\s*)?",
        r"^\s*good\s+afternoon\s*,?\s*(sir\.?\s*)?",
        r"^\s*good\s+evening\s*,?\s*(sir\.?\s*)?",
        r"^\s*good\s+night\s*,?\s*(sir\.?\s*)?",
    ]

    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    return cleaned.lstrip(" ,.-")


def _quick_intent_check(text):
    lower = text.lower().strip()

    if is_explicit_greeting(lower):
        return "greeting"
    if re.search(r"\b(weather|temperature|forecast|rain|sunny|snow)\b", lower):
        return "weather"
    if re.search(r"\b(news|headlines|latest news)\b", lower):
        return "news"
    if re.search(r"\b(turn on|turn off|lights?|lamps?|brightness|dim|bright)\b", lower):
        return "lights"
    if re.search(r"\b(add|create|schedule|book|set up)\b", lower) and re.search(r"\b(calendar|event|meeting|appointment)\b", lower):
        return "calendar_add"
    if re.search(r"\b(calendar|schedule|agenda|what do i have|my day|my week|tomorrow)\b", lower):
        return "calendar_read"
    if re.search(r"\b(cpu|ram|memory|disk|system status|pc status|performance)\b", lower):
        return "system"
    if re.search(r"\b(camera|webcam|see|look at|identify|recognize)\b", lower):
        return "vision"
    if re.search(r"\b(time|date|what day|what month|what year|clock)\b", lower):
        return "time"
    if re.search(r"\b(leave|when should i leave|what time should i leave|get to airport|airport)\b", lower) and re.search(r"\b(flight|plane|airport)\b", lower):
        return "travel_plan"

    return None


def _parse_iso_datetime(value):
    if not value or "T" not in value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return None


def _extract_flight_event(events):
    keywords = ["flight", "plane", "airport", "departure"]
    timed = []

    for event in events:
        if event.get("all_day"):
            continue

        summary = event.get("summary", "")
        location = event.get("location", "")
        description = event.get("description", "")
        combined = f"{summary} {location} {description}".lower()

        if any(k in combined for k in keywords):
            parsed_start = _parse_iso_datetime(event.get("start"))
            if parsed_start:
                timed.append((parsed_start, event))

    if not timed:
        return None, None

    timed.sort(key=lambda x: x[0])
    return timed[0]


def _extract_times_from_text(text):
    matches = re.findall(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b", text)
    times = []
    seen = set()
    for hour, minute in matches:
        hhmm = f"{int(hour):02d}:{minute}"
        if hhmm in seen:
            continue
        seen.add(hhmm)
        times.append(hhmm)
    return times


def _find_best_departure_time(candidate_times, target_dt):
    if not candidate_times:
        return None

    target_minutes = target_dt.hour * 60 + target_dt.minute
    parsed = []
    for hhmm in candidate_times:
        h, m = hhmm.split(":")
        parsed.append((int(h) * 60 + int(m), hhmm))

    before = [t for t in parsed if t[0] <= target_minutes]
    if before:
        before.sort(key=lambda x: x[0], reverse=True)
        return before[0][1]

    parsed.sort(key=lambda x: x[0])
    return parsed[0][1]


def _handle_travel_plan(user_input):
    calendar_data = get_events_data(user_input)
    if calendar_data.get("error"):
        return "Sorry Sir, I could not read your calendar right now, so I cannot plan the departure yet."

    events = calendar_data.get("events", [])
    flight_start, flight_event = _extract_flight_event(events)
    if not flight_event or not flight_start:
        return "I could not find a timed flight in your calendar for that period, Sir. Tell me the flight time and I will plan your departure."

    target_airport_arrival = flight_start - timedelta(hours=2)
    date_phrase = target_airport_arrival.strftime("%Y-%m-%d")
    time_phrase = target_airport_arrival.strftime("%H:%M")
    flight_time = flight_start.strftime("%H:%M")

    train_query = f"train Trondheim to Trondheim Airport {date_phrase} around {time_phrase}"
    search_results = web_search(train_query, max_results=8)

    if not search_results:
        return (
            f"I found your flight '{flight_event.get('summary', 'Flight')}' at {flight_time}, Sir. "
            f"You should aim to be at the airport around {time_phrase}. "
            f"I could not verify train departures right now, so please check Vy or Entur for the latest times."
        )

    candidate_times = _extract_times_from_text(search_results)
    suggested_departure = _find_best_departure_time(candidate_times, target_airport_arrival)

    if not suggested_departure:
        return (
            f"I found your flight '{flight_event.get('summary', 'Flight')}' at {flight_time}, Sir. "
            f"You should aim to be at the airport around {time_phrase}. "
            f"I searched for trains from Trondheim but could not verify an exact departure from the results."
        )

    return (
        f"I found your flight '{flight_event.get('summary', 'Flight')}' at {flight_time}, Sir. "
        f"To arrive around {time_phrase}, a good target train departure is about {suggested_departure} from Trondheim. "
        f"Please verify the exact platform and live schedule before you leave."
    )


def _intent_clarification_prompt(text):
    return (
        "I want to make sure I understood you correctly, Sir. "
        "Do you want weather, calendar, lights, news, system status, vision, time, travel planning, or a web search?"
    )


def _intent_from_clarification_reply(text):
    lower = text.lower().strip()
    mapping = {
        "weather": "weather",
        "calendar": "calendar_read",
        "calendar read": "calendar_read",
        "calendar add": "calendar_add",
        "lights": "lights",
        "light": "lights",
        "news": "news",
        "system": "system",
        "system status": "system",
        "vision": "vision",
        "camera": "vision",
        "time": "time",
        "travel": "travel_plan",
        "travel planning": "travel_plan",
        "airport": "travel_plan",
        "web search": "search",
        "search": "search",
    }

    for key, intent in mapping.items():
        if key in lower:
            return intent
    return None


def classify_intent_with_confidence(text):
    quick_intent = _quick_intent_check(text)
    if quick_intent:
        return quick_intent, True

    registry_intent = PLUGIN_REGISTRY.resolve_intent(text)
    if registry_intent:
        return registry_intent, True

    intent_list = "\n".join(f"{key}: {desc}" for key, desc in INTENTS.items())
    prompt = f"""You are an intent classifier. Output exactly one word from the list below. No explanation.

{intent_list}

Input: "{text}"
Output:"""
    try:
        response = ollama.chat(model=INTENT_MODEL, messages=[
            {"role": "system", "content": "You are a strict classifier. Reply with exactly one intent name. Nothing else."},
            {"role": "user", "content": prompt},
        ])
        raw = response["message"]["content"].strip().lower().replace('"', '').replace("'", "")
    except Exception as e:
        print(f"⚠️ Intent classifier failed: {e}")
        return "chat", False

    print(f"🔍 Raw intent response: {raw}")

    normalized = raw.replace("-", "_").strip()
    if normalized in INTENTS:
        return normalized, True

    aliases = {
        "camera": "vision", "webcam": "vision", "see": "vision",
        "look": "vision", "identify": "vision", "recognize": "vision",
    }

    found = []
    for key in INTENTS:
        if re.search(rf"\b{re.escape(key)}\b", normalized):
            found.append(key)

    for alias, mapped_intent in aliases.items():
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            found.append(mapped_intent)

    found = list(dict.fromkeys(found))
    if len(found) == 1:
        return found[0], True

    if len(found) > 1:
        registry_intent = PLUGIN_REGISTRY.resolve_intent(text)
        if registry_intent:
            return registry_intent, True
        return "chat", False

    registry_intent = PLUGIN_REGISTRY.resolve_intent(text)
    if registry_intent:
        return registry_intent, True

    return "chat", False

def classify_intent(text):
    intent, _ = classify_intent_with_confidence(text)
    return intent


def _handle_add_event(text):
    prompt = f"""The user said: "{text}"
Current date and time: {get_current_time()}

Extract the event details and return ONLY a JSON object with:
- "summary": the event title/name
- "date": the date in YYYY-MM-DD format
- "start_time": start time in HH:MM format (24h)
- "end_time": end time in HH:MM format (24h), or null if not specified

Example: {{"summary": "Meeting with Erik", "date": "2026-03-25", "start_time": "14:00", "end_time": "15:00"}}
Reply with ONLY the JSON, nothing else."""
    response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
    reply = response["message"]["content"].strip()
    try:
        data = json.loads(reply)
        return add_event(data["summary"], data["date"], data["start_time"], data.get("end_time"))
    except Exception as e:
        print(f"⚠️ Failed to parse event: {e}")
        return "Failed to parse event details"


def _tool_weather(_user_input):
    weather = get_weather()
    if not weather:
        return {"status": "error", "message": "Sorry Sir, I could not fetch weather right now."}
    return {"status": "success", "facts": {"weather": weather}}


def _tool_news(_user_input):
    news = fetch_news()
    if not news:
        return {"status": "error", "message": "Sorry Sir, I could not fetch the latest news right now."}
    return {"status": "success", "facts": {"headlines": news}}


def _tool_search(user_input):
    results = web_search(user_input)
    if not results:
        return {"status": "error", "message": "I could not verify that with web search right now, Sir."}
    return {"status": "success", "facts": {"query": user_input, "results": results}}


def _tool_system(_user_input):
    status = get_system_status()
    if not status:
        return {"status": "error", "message": "Sorry Sir, I could not read system status right now."}
    return {"status": "success", "facts": {"system_status": status}}


def _tool_vision(user_input):
    description = see(user_input)
    if not description:
        return {"status": "error", "message": "Sorry Sir, I could not capture or analyze the camera image."}
    return {"status": "success", "facts": {"vision_description": description}}


def _tool_time(_user_input):
    return {"status": "success", "facts": {"current_time": get_current_time()}}


def _tool_lights(user_input):
    action = handle_lights(user_input)
    if not action or action == "No action taken":
        return {"status": "error", "message": "I could not safely apply that light command, Sir."}
    return {"status": "success", "direct_reply": f"{action}."}


def _tool_calendar_read(user_input):
    events = get_events(user_input)
    if not events:
        return {"status": "error", "message": "Sorry Sir, I could not read your calendar right now."}
    if events.startswith("No events scheduled"):
        return {"status": "success", "direct_reply": events}
    return {"status": "success", "direct_reply": f"Here is your schedule: {events}"}


def _tool_calendar_add(user_input):
    result = _handle_add_event(user_input)
    if not result or result.startswith("Failed"):
        return {"status": "error", "message": "I could not add that event, Sir. Please repeat with date and time."}
    return {"status": "success", "direct_reply": result}


TOOL_REGISTRY = {
    "weather": _tool_weather,
    "news": _tool_news,
    "search": _tool_search,
    "system": _tool_system,
    "vision": _tool_vision,
    "time": _tool_time,
    "lights": _tool_lights,
    "calendar_read": _tool_calendar_read,
    "calendar_add": _tool_calendar_add,
}


def _run_tool_intent(intent, user_input):
    handler = TOOL_REGISTRY.get(intent)
    if not handler:
        return None
    try:
        return handler(user_input)
    except Exception as e:
        print(f"⚠️ Tool '{intent}' failed: {e}")
        return {"status": "error", "message": f"I could not complete {intent} right now, Sir."}


def _grounded_response(intent, user_input, facts):
    facts_json = json.dumps(facts, ensure_ascii=True)
    grounded_system = (
        "You are JARVIS. Respond naturally in short speech. "
        "Use ONLY the verified facts provided. "
        "Do not invent details. If facts are insufficient, say you could not verify. "
        "No bullet points, no markdown."
    )
    grounded_user = (
        f"Intent: {intent}\n"
        f"User request: {user_input}\n"
        f"Verified facts JSON: {facts_json}\n"
        "Answer the request using only these facts."
    )
    response = ollama.chat(model=OLLAMA_MODEL, messages=[
        {"role": "system", "content": grounded_system},
        {"role": "user", "content": grounded_user},
    ])
    reply = response["message"]["content"].strip()
    return _strip_leading_salutation(reply)


def ask_ollama_with_intent(user_input, intent):
    print(f"🧠 Intent: {intent}")

    if intent == "greeting" and not is_explicit_greeting(user_input):
        intent = "chat"

    if intent == "greeting":
        greeting = _time_relative_greeting()

        if should_offer_morning_brief(user_input):
            weather = get_weather()
            now = get_current_time()
            today_events = get_events("today")
            calendar_line = (
                f"Here is your schedule for today: {today_events}"
                if today_events
                else "I could not read your calendar right now."
            )
            reply = (
                f"{greeting}, Sir. It is {now}. {weather} "
                f"{calendar_line} "
                f"Would you like to hear the latest news?"
            )
        else:
            reply = f"{greeting}, Sir. How can I help you?"

        add_to_conversation("user", user_input)
        add_to_conversation("assistant", reply)
        return reply
    elif intent == "travel_plan":
        reply = _handle_travel_plan(user_input)
        add_to_conversation("user", user_input)
        add_to_conversation("assistant", reply)
        return reply
    elif intent in TOOL_REGISTRY:
        tool_result = _run_tool_intent(intent, user_input)
        if not tool_result or tool_result.get("status") != "success":
            reply = (tool_result or {}).get("message", "I could not verify that right now, Sir.")
            add_to_conversation("user", user_input)
            add_to_conversation("assistant", reply)
            return reply

        if "direct_reply" in tool_result:
            reply = tool_result["direct_reply"]
        else:
            reply = _grounded_response(intent, user_input, tool_result.get("facts", {}))

        add_to_conversation("user", user_input)
        add_to_conversation("assistant", reply)
        return reply

    add_to_conversation("user", user_input)
    response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)
    reply = response["message"]["content"]

    # Non-greeting intents should not begin with a greeting salutation.
    if intent != "greeting":
        reply = _strip_leading_salutation(reply)

    add_to_conversation("assistant", reply)
    return reply


def main():
    if TEXT_MODE:
        print("JARVIS is ready. Type your message, Ctrl+C to quit.")
    else:
        print("JARVIS is ready. Speak at any time, Ctrl+C to quit.")

    pending_query = None
    speech_thread = None

    while True:
        if TEXT_MODE:
            text = input("You: ").strip()
        else:
            audio = record_audio()
            text = transcribe(audio)
            print(f"🗣 You: {text}")

            if not text:
                continue

            # Wake-word gate in voice mode.
            if _contains_wake_word(text):
                if is_speaking():
                    stop_speaking()
                    print("🛑 Speech interrupted. Listening...")
                text = _strip_wake_word(text)
                if not text:
                    continue
            else:
                # Ignore accidental transcripts until user addresses Jarvis.
                continue

        if not text:
            continue

        if pending_query:
            chosen_intent = _intent_from_clarification_reply(text)
            if chosen_intent:
                reply = ask_ollama_with_intent(pending_query, chosen_intent)
                speech_thread = _start_speaking_background(reply)
                if chosen_intent == "greeting" and should_offer_morning_brief(pending_query):
                    pending_query = None
                else:
                    pending_query = None
                continue

        intent, confident = classify_intent_with_confidence(text)
        if not confident:
            reply = _intent_clarification_prompt(text)
            add_to_conversation("user", text)
            add_to_conversation("assistant", reply)
            speech_thread = _start_speaking_background(reply)
            pending_query = text
            continue
        reply = ask_ollama_with_intent(text, intent)
        speech_thread = _start_speaking_background(reply)

        if intent == "greeting" and should_offer_morning_brief(text):
            if TEXT_MODE:
                answer = input("You: ").strip()
            else:
                audio = record_audio()
                answer = transcribe(audio)
                print(f"🗣 You: {answer}")
            if answer and any(w in answer.lower() for w in ["yes", "yeah", "sure", "please", "yep"]):
                news = fetch_news()
                if news:
                    add_to_conversation("user", f"[Here are today's news headlines. Read them out naturally as speech, one sentence each, no bullet points, no asterisks, no markdown, no formatting. Just speak them.]\n{news}")
                    response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)
                    news_reply = response["message"]["content"]
                    add_to_conversation("assistant", news_reply)
                    speech_thread = _start_speaking_background(news_reply)


if __name__ == "__main__":
    main()

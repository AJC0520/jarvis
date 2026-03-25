import os
import json
import asyncio
import re
import threading
from datetime import datetime, timedelta
import ollama
from dotenv import load_dotenv

load_dotenv()

from jarvis.audio import record_audio, transcribe, speak, stop_speaking, is_speaking, listen_for_wake_word
from jarvis.plugin_registry import PLUGIN_REGISTRY
from jarvis.plugins.lights import handle_lights
from jarvis.plugins.search import web_search, get_current_time, fetch_news
from jarvis.plugins.weather import get_weather
from jarvis.plugins.calendar import get_events, add_event, get_events_data
from jarvis.plugins.system import get_system_status
from jarvis.plugins.vision import see
from jarvis.state import ConversationState
from jarvis.rag import get_relevant_facts

TEXT_MODE = True  # Set to True to type input, False to use voice

# Voice input mode (only used when TEXT_MODE = False):
#   "wake_word" — always-on listening via OpenWakeWord (say "hey jarvis" to activate)
#   "ptt"       — press Enter to start recording, silence ends it
VOICE_INPUT_MODE = os.getenv("VOICE_INPUT_MODE", "wake_word")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "fotiecodes/jarvis")
TOOL_CALL_MODEL = os.getenv("TOOL_CALL_MODEL", OLLAMA_MODEL)

SYSTEM_PROMPT = """You are JARVIS, a helpful AI assistant.
Keep responses short and conversational — you are speaking out loud, not writing.
No bullet points, no markdown, just natural speech. Use "Sir" when speaking to me.
When web search results are provided, use them to give an informed, up-to-date answer."""

conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
MAX_CONVERSATION_MESSAGES = int(os.getenv("MAX_CONVERSATION_MESSAGES", "30"))

# Global state for the terminal (voice) loop; server.py creates per-connection instances
_global_state = ConversationState()

# Intents where RAG lookup is skipped (fast/deterministic, personal context not useful)
SKIP_RAG_INTENTS = {"greeting", "time", "lights"}

INTENTS = {
    "greeting": "A greeting or hello directed at Jarvis (e.g. hello jarvis, hey jarvis, good morning)",
    "weather": "Asking about weather, temperature, or forecast",
    "news": "Asking for latest headlines, current news, or today's news",
    "travel_plan": "Planning when to leave for airport or a travel connection based on event timing",
    "lights": "Controlling lights, lamps, brightness, or colors (NOT flights)",
    "calendar_read": "Checking schedule, calendar, agenda, or upcoming events",
    "calendar_add": "Adding, creating, or scheduling a new event or meeting",
    "vision": "Asking to look at, see, identify, or recognize something via webcam/camera, asking what i am holding",
    "system": "Asking about THIS computer's hardware status: CPU usage, RAM usage, memory, disk usage, or PC performance. NOT for questions about people.",
    "time": "Asking what time or date it is",
    "search": "Asking a factual question, requesting a web search, or asking about a person, place, or thing",
    "chat": "Personal, philosophical, or conversational question not handled by any other intent (e.g. 'who am I', 'how are you', 'what do you think')",
}


INTENT_MODEL = os.getenv("INTENT_MODEL")
WAKE_WORD = os.getenv("WAKE_WORD", "jarvis").strip().lower()

# ─────────────────────────────────────────────
#  Ollama tool schemas for native tool calling
# ─────────────────────────────────────────────
OLLAMA_TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather and temperature.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "get_news",
        "description": "Fetch the latest news headlines.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web for current information.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "The search query."},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "get_system_status",
        "description": "Get CPU, RAM, and disk usage of this PC.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "get_calendar",
        "description": "Read upcoming calendar events.",
        "parameters": {"type": "object", "properties": {
            "time_period": {"type": "string", "description": "e.g. today, tomorrow, this week"},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "get_current_time",
        "description": "Get the current date and time.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "control_lights",
        "description": "Turn Philips Hue lights on/off, change colour or brightness.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The full light command as the user stated it."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "see_camera",
        "description": "Capture a webcam image and describe what is visible.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "What to look for or identify."},
        }, "required": []},
    }},
]

_TOOL_CALL_TO_INTENT = {
    "get_weather": "weather",
    "get_news": "news",
    "web_search": "search",
    "get_system_status": "system",
    "get_calendar": "calendar_read",
    "get_current_time": "time",
    "control_lights": "lights",
    "see_camera": "vision",
}


# ─────────────────────────────────────────────
#  Core helpers
# ─────────────────────────────────────────────


def _start_speaking_background(reply):
    stop_speaking()
    thread = threading.Thread(target=lambda: asyncio.run(speak(reply)), daemon=True)
    thread.start()
    return thread


def _trim_conversation_history():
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
        r"\bhello\b", r"\bhi\b", r"\bhey\b",
        r"\bgood\s+morning\b", r"\bgood\s+afternoon\b",
        r"\bgood\s+evening\b", r"\bwake\s+up\b",
    ]
    has_greeting_word = any(re.search(p, lower) for p in greeting_patterns)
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


def _state_hinted_intent(text: str, state: ConversationState) -> str | None:
    """
    For short follow-up phrases, carry forward the previous intent so
    multi-turn conversations don't re-classify unnecessarily.
    e.g. "what about tomorrow?" after a calendar query stays as calendar_read.
    """
    if not state or not state.last_intent:
        return None
    lower = text.lower().strip()
    follow_ups = ("what about", "and ", "how about", "also ", "what if", "what time")
    if any(lower.startswith(p) for p in follow_ups) and len(lower.split()) <= 6:
        return state.last_intent
    return None


# ─────────────────────────────────────────────
#  Intent classification
# ─────────────────────────────────────────────

_CHAT_PATTERNS = re.compile(
    r"\b(who am i|who are you|how are you|what do you think|are you|do you|"
    r"what is your|tell me about yourself|do you like|can you|will you|"
    r"what are you|why are you|how do you feel)\b",
    re.IGNORECASE,
)

def _quick_intent_check(text):
    lower = text.lower().strip()
    if is_explicit_greeting(lower):
        return "greeting"
    if _CHAT_PATTERNS.search(lower):
        return "chat"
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


# ─────────────────────────────────────────────
#  Tool handlers
# ─────────────────────────────────────────────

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
        combined = f"{event.get('summary','')} {event.get('location','')} {event.get('description','')}".lower()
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
    times, seen = [], set()
    for hour, minute in matches:
        hhmm = f"{int(hour):02d}:{minute}"
        if hhmm not in seen:
            seen.add(hhmm)
            times.append(hhmm)
    return times


def _find_best_departure_time(candidate_times, target_dt):
    if not candidate_times:
        return None
    target_minutes = target_dt.hour * 60 + target_dt.minute
    parsed = [(int(h) * 60 + int(m), f"{h}:{m}") for hhmm in candidate_times for h, m in [hhmm.split(":")]]
    before = [t for t in parsed if t[0] <= target_minutes]
    if before:
        return max(before, key=lambda x: x[0])[1]
    return min(parsed, key=lambda x: x[0])[1]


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


def _tool_weather(_): return {"status": "success", "facts": {"weather": get_weather()}} if get_weather() else {"status": "error", "message": "Sorry Sir, I could not fetch weather right now."}
def _tool_news(_): return {"status": "success", "facts": {"headlines": fetch_news()}} if fetch_news() else {"status": "error", "message": "Sorry Sir, I could not fetch the latest news right now."}
def _tool_search(u): results = web_search(u); return {"status": "success", "facts": {"query": u, "results": results}} if results else {"status": "error", "message": "I could not verify that with web search right now, Sir."}
def _tool_system(_): s = get_system_status(); return {"status": "success", "facts": {"system_status": s}} if s else {"status": "error", "message": "Sorry Sir, I could not read system status right now."}
def _tool_vision(u): d = see(u); return {"status": "success", "facts": {"vision_description": d}} if d else {"status": "error", "message": "Sorry Sir, I could not capture or analyze the camera image."}
def _tool_time(_): return {"status": "success", "facts": {"current_time": get_current_time()}}
def _tool_lights(u): a = handle_lights(u); return {"status": "success", "direct_reply": f"{a}."} if a and a != "No action taken" else {"status": "error", "message": "I could not safely apply that light command, Sir."}
def _tool_calendar_read(u): e = get_events(u); return ({"status": "error", "message": "Sorry Sir, I could not read your calendar right now."} if not e else {"status": "success", "direct_reply": e} if e.startswith("No events scheduled") else {"status": "success", "direct_reply": f"Here is your schedule: {e}"})
def _tool_calendar_add(u): r = _handle_add_event(u); return {"status": "success", "direct_reply": r} if r and not r.startswith("Failed") else {"status": "error", "message": "I could not add that event, Sir. Please repeat with date and time."}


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


def _grounded_response(intent, user_input, facts, rag_facts=""):
    facts_json = json.dumps(facts, ensure_ascii=True)
    grounded_system = (
        "You are JARVIS. Respond naturally in short speech. "
        "Use ONLY the verified facts provided. "
        "Do not invent details. If facts are insufficient, say you could not verify. "
        "No bullet points, no markdown."
    )
    if rag_facts:
        grounded_system += f"\n{rag_facts}"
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
    return _strip_leading_salutation(response["message"]["content"].strip())


# ─────────────────────────────────────────────
#  Main response functions
# ─────────────────────────────────────────────

def ask_ollama_with_intent(user_input, intent, state: ConversationState = None):
    print(f"🧠 Intent: {intent}")

    if intent == "greeting" and not is_explicit_greeting(user_input):
        intent = "chat"

    rag_facts = "" if intent in SKIP_RAG_INTENTS else get_relevant_facts(user_input)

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

    elif intent == "travel_plan":
        reply = _handle_travel_plan(user_input)

    elif intent in TOOL_REGISTRY:
        tool_result = _run_tool_intent(intent, user_input)
        if not tool_result or tool_result.get("status") != "success":
            reply = (tool_result or {}).get("message", "I could not verify that right now, Sir.")
        elif "direct_reply" in tool_result:
            reply = tool_result["direct_reply"]
        else:
            reply = _grounded_response(intent, user_input, tool_result.get("facts", {}), rag_facts)

    else:
        # Chat path: inject state context and RAG facts into system prompt
        add_to_conversation("user", user_input)

        ctx_parts = []
        if state:
            ctx = state.build_context_snippet()
            if ctx:
                ctx_parts.append(ctx)
        if rag_facts:
            ctx_parts.append(rag_facts)

        if ctx_parts:
            augmented = list(conversation)
            augmented[0] = {"role": "system", "content": SYSTEM_PROMPT + "\n" + " ".join(ctx_parts)}
            response = ollama.chat(model=OLLAMA_MODEL, messages=augmented)
        else:
            response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)

        reply = _strip_leading_salutation(response["message"]["content"])
        add_to_conversation("assistant", reply)

        if state:
            state.update(intent)
        return reply

    add_to_conversation("user", user_input)
    add_to_conversation("assistant", reply)
    if state:
        state.update(intent)
    return reply


def ask_with_tool_calling(user_input: str, state: ConversationState = None) -> str | None:
    """
    Attempt Ollama native tool calling. Returns a reply on success, or None
    if the model doesn't support tools= or no tool is invoked — caller should
    fall back to the clarification prompt.
    """
    try:
        response = ollama.chat(
            model=TOOL_CALL_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_input},
            ],
            tools=OLLAMA_TOOLS,
        )
    except Exception as e:
        print(f"⚠️ Tool calling failed (model may not support tools=): {e}")
        return None

    message = response.get("message", {})
    tool_calls = message.get("tool_calls") or []

    if not tool_calls:
        # Model chose to reply with text — use it directly
        text_reply = (message.get("content") or "").strip()
        if text_reply:
            text_reply = _strip_leading_salutation(text_reply)
            add_to_conversation("user", user_input)
            add_to_conversation("assistant", text_reply)
            if state:
                state.update("chat")
            return text_reply
        return None

    call = tool_calls[0]
    fn_name = call.get("function", {}).get("name", "")
    fn_args = call.get("function", {}).get("arguments", {}) or {}

    intent = _TOOL_CALL_TO_INTENT.get(fn_name)
    if not intent:
        print(f"⚠️ Unknown tool call: {fn_name}")
        return None

    # Map tool call arguments to the right user_input for each handler
    tool_input = user_input
    if fn_name == "web_search" and "query" in fn_args:
        tool_input = fn_args["query"]
    elif fn_name == "get_calendar" and "time_period" in fn_args:
        tool_input = fn_args["time_period"]
    elif fn_name == "control_lights" and "command" in fn_args:
        tool_input = fn_args["command"]
    elif fn_name == "see_camera" and "question" in fn_args:
        tool_input = fn_args["question"]

    print(f"🛠️ Tool call: {fn_name}({tool_input!r})")
    tool_result = _run_tool_intent(intent, tool_input)
    if not tool_result or tool_result.get("status") != "success":
        return None

    if "direct_reply" in tool_result:
        reply = tool_result["direct_reply"]
    else:
        rag_facts = "" if intent in SKIP_RAG_INTENTS else get_relevant_facts(user_input)
        reply = _grounded_response(intent, user_input, tool_result.get("facts", {}), rag_facts)

    add_to_conversation("user", user_input)
    add_to_conversation("assistant", reply)
    if state:
        state.update(intent)
    return reply


# ─────────────────────────────────────────────
#  Terminal main loop
# ─────────────────────────────────────────────

def main():
    if TEXT_MODE:
        print("JARVIS is ready. Type your message, Ctrl+C to quit.")
    elif VOICE_INPUT_MODE == "ptt":
        print("JARVIS is ready. Press Enter to speak, Ctrl+C to quit.")
    else:
        print("JARVIS is ready. Say 'Hey JARVIS' to activate, Ctrl+C to quit.")

    pending_query = None
    speech_thread = None

    while True:
        if TEXT_MODE:
            text = input("You: ").strip()

        elif VOICE_INPUT_MODE == "ptt":
            input("[ Press Enter to speak ]")
            if is_speaking():
                stop_speaking()
            audio = record_audio()
            text = transcribe(audio)
            print(f"🗣 You: {text}")
            if not text:
                continue

        else:  # wake_word mode
            listen_for_wake_word()
            if is_speaking():
                stop_speaking()
                print("🛑 Speech interrupted. Listening...")
            audio = record_audio()
            text = transcribe(audio)
            print(f"🗣 You: {text}")
            if not text:
                continue

        if not text:
            continue

        if pending_query:
            chosen_intent = _intent_from_clarification_reply(text)
            if chosen_intent:
                reply = ask_ollama_with_intent(pending_query, chosen_intent, _global_state)
                speech_thread = _start_speaking_background(reply)
                pending_query = None
                continue

        # State-based follow-up hint
        hinted = _state_hinted_intent(text, _global_state)
        if hinted:
            intent, confident = hinted, True
        else:
            intent, confident = classify_intent_with_confidence(text)

        if not confident:
            # Try native tool calling before falling back to clarification
            tc_reply = ask_with_tool_calling(text, _global_state)
            if tc_reply:
                speech_thread = _start_speaking_background(tc_reply)
                continue
            reply = _intent_clarification_prompt(text)
            add_to_conversation("user", text)
            add_to_conversation("assistant", reply)
            speech_thread = _start_speaking_background(reply)
            pending_query = text
            continue

        reply = ask_ollama_with_intent(text, intent, _global_state)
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
                    _start_speaking_background(news_reply)


if __name__ == "__main__":
    main()

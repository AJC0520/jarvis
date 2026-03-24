import os
import json
import asyncio
import re
from datetime import datetime
import ollama
from dotenv import load_dotenv

load_dotenv()

from jarvis.audio import record_audio, transcribe, speak
from jarvis.plugins.lights import handle_lights
from jarvis.plugins.search import web_search, get_current_time, fetch_news
from jarvis.plugins.weather import get_weather
from jarvis.plugins.calendar import get_events, add_event
from jarvis.plugins.system import get_system_status
from jarvis.plugins.vision import see

TEXT_MODE = True  # Set to True to type input, False to use voice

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

    return None


def _intent_clarification_prompt(text):
    return (
        "I want to make sure I understood you correctly, Sir. "
        "Do you want weather, calendar, lights, news, system status, vision, time, or a web search?"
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
        return "chat", False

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
    elif intent == "weather":
        weather = get_weather()
        user_input = f"{user_input}\n\n[{weather}]"
    elif intent == "news":
        news = fetch_news()
        if news:
            user_input = (
                f"{user_input}\n\n"
                f"[Here are today's news headlines. Read them out naturally as speech, one sentence each, "
                f"no bullet points, no asterisks, no markdown, no formatting. Just speak them.]\n{news}"
            )
        else:
            user_input = (
                f"{user_input}\n\n"
                f"[News fetch failed. Apologize briefly and ask me to try again in a moment.]"
            )
    elif intent == "calendar_add":
        result = _handle_add_event(user_input)
        user_input = f"{user_input}\n\n[{result}. Confirm briefly what you added.]"
    elif intent == "calendar_read":
        events = get_events(user_input)
        if not events:
            reply = "Sorry Sir, I could not read your calendar right now. Please try again."
        elif events.startswith("No events scheduled"):
            reply = f"{events}"
        else:
            reply = f"Here is your schedule: {events}"

        add_to_conversation("user", user_input)
        add_to_conversation("assistant", reply)
        return reply
    elif intent == "lights":
        action = handle_lights(user_input)
        user_input = f"{user_input}\n\n[Lighting result: {action}. If this is a status report, answer the question directly. If an action was performed, confirm briefly what you changed.]"
    elif intent == "system":
        status = get_system_status()
        user_input = f"{user_input}\n\n[{status} Report this naturally as speech, no formatting.]"
    elif intent == "vision":
        description = see(user_input)
        user_input = f"{user_input}\n\n[The webcam captured an image. Here is what was seen: {description}. Describe it naturally as speech.]"
    elif intent == "search":
        search_results = web_search(user_input)
        if search_results:
            user_input = f"{user_input}\n\nUse the following web search results to give a specific, factual answer. Do not say 'check the website' — extract the answer from the results:\n{search_results}"
        else:
            user_input = f"{user_input}\n\n[Web search did not return results. Say you could not verify the answer and ask for a narrower query.]"
    elif intent == "time":
        user_input = f"{user_input}\n\n[Current date and time: {get_current_time()}]"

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

    while True:
        if TEXT_MODE:
            text = input("You: ").strip()
        else:
            audio = record_audio()
            text = transcribe(audio)
            print(f"🗣 You: {text}")
        if not text:
            continue

        if pending_query:
            chosen_intent = _intent_from_clarification_reply(text)
            if chosen_intent:
                reply = ask_ollama_with_intent(pending_query, chosen_intent)
                asyncio.run(speak(reply))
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
            asyncio.run(speak(reply))
            pending_query = text
            continue
        reply = ask_ollama_with_intent(text, intent)
        asyncio.run(speak(reply))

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
                    asyncio.run(speak(news_reply))


if __name__ == "__main__":
    main()

import os
import json
import asyncio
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

INTENTS = {
    "greeting": "A morning greeting or hello (e.g. good morning, hey jarvis, wake up)",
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

def classify_intent(text):
    intent_list = "\n".join(f"{key}: {desc}" for key, desc in INTENTS.items())
    prompt = f"""You are an intent classifier. Output exactly one word from the list below. No explanation.

{intent_list}

Input: "{text}"
Output:"""
    response = ollama.chat(model=INTENT_MODEL, messages=[
        {"role": "system", "content": "You are a strict classifier. Reply with exactly one intent name. Nothing else."},
        {"role": "user", "content": prompt},
    ])
    raw = response["message"]["content"].strip().lower().replace('"', '').replace("'", "")
    print(f"🔍 Raw intent response: {raw}")

    aliases = {
        "camera": "vision", "webcam": "vision", "see": "vision",
        "look": "vision", "identify": "vision", "recognize": "vision",
    }
    for alias, intent in aliases.items():
        if alias in raw:
            return intent
    for key in INTENTS:
        if key in raw:
            return key
    return "chat"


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

    if intent == "greeting":
        weather = get_weather()
        now = get_current_time()
        user_input = f"{user_input}\n\n[{now}. {weather}. Give a brief morning greeting with the weather, day and date. End by asking if I'd like to hear the latest news.]"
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
        user_input = f"{user_input}\n\n[Here is the calendar. Read it out naturally as speech, no bullet points, no formatting.]\n{events}"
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
    elif intent == "time":
        user_input = f"{user_input}\n\n[Current date and time: {get_current_time()}]"

    conversation.append({"role": "user", "content": user_input})
    response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)
    reply = response["message"]["content"]
    conversation.append({"role": "assistant", "content": reply})
    return reply


def main():
    if TEXT_MODE:
        print("JARVIS is ready. Type your message, Ctrl+C to quit.")
    else:
        print("JARVIS is ready. Speak at any time, Ctrl+C to quit.")

    while True:
        if TEXT_MODE:
            text = input("You: ").strip()
        else:
            audio = record_audio()
            text = transcribe(audio)
            print(f"🗣 You: {text}")
        if not text:
            continue
        intent = classify_intent(text)
        reply = ask_ollama_with_intent(text, intent)
        asyncio.run(speak(reply))

        if intent == "greeting":
            if TEXT_MODE:
                answer = input("You: ").strip()
            else:
                audio = record_audio()
                answer = transcribe(audio)
                print(f"🗣 You: {answer}")
            if answer and any(w in answer.lower() for w in ["yes", "yeah", "sure", "please", "yep"]):
                news = fetch_news()
                if news:
                    conversation.append({"role": "user", "content": f"[Here are today's news headlines. Read them out naturally as speech, one sentence each, no bullet points, no asterisks, no markdown, no formatting. Just speak them.]\n{news}"})
                    response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)
                    news_reply = response["message"]["content"]
                    conversation.append({"role": "assistant", "content": news_reply})
                    asyncio.run(speak(news_reply))


if __name__ == "__main__":
    main()

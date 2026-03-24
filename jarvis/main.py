import os
import asyncio
import ollama
from dotenv import load_dotenv

load_dotenv()

from jarvis.audio import record_audio, transcribe, speak
from jarvis.plugins.lights import needs_lights, handle_lights
from jarvis.plugins.search import needs_search, needs_time, web_search, get_current_time, fetch_news
from jarvis.plugins.weather import get_weather
from jarvis.plugins.calendar import needs_calendar, get_todays_events
from jarvis.plugins.system import needs_system, get_system_status
from jarvis.plugins.deals import needs_deals, search_deals

TEXT_MODE = True  # Set to True to type input, False to use voice

GREETING_KEYWORDS = ["good morning", "morning jarvis", "wake up", "hello jarvis", "hey jarvis"]

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "fotiecodes/jarvis")

SYSTEM_PROMPT = """You are JARVIS, a helpful AI assistant.
Keep responses short and conversational — you are speaking out loud, not writing.
No bullet points, no markdown, just natural speech. Use "Sir" when speaking to me.
When web search results are provided, use them to give an informed, up-to-date answer."""

conversation = [{"role": "system", "content": SYSTEM_PROMPT}]


WEATHER_KEYWORDS = ["weather", "temperature", "forecast", "how cold", "how warm", "rain"]

def is_greeting(text):
    lower = text.lower()
    return any(kw in lower for kw in GREETING_KEYWORDS)


def needs_weather(text):
    lower = text.lower()
    return any(kw in lower for kw in WEATHER_KEYWORDS)


def ask_ollama(user_input):
    if is_greeting(user_input):
        weather = get_weather()
        now = get_current_time()
        user_input = f"{user_input}\n\n[{now}. {weather}. Give a brief morning greeting with the weather, day and date. End by asking if I'd like to hear the latest news.]"
    elif needs_weather(user_input):
        weather = get_weather()
        user_input = f"{user_input}\n\n[{weather}]"
    elif needs_lights(user_input):
        action = handle_lights(user_input)
        user_input = f"{user_input}\n\n[Light action performed: {action}. Confirm briefly what you did.]"
    elif needs_calendar(user_input):
        events = get_todays_events()
        user_input = f"{user_input}\n\n[Here is today's calendar. Read it out naturally as speech, no bullet points, no formatting.]\n{events}"
    elif needs_deals(user_input):
        deals = search_deals(user_input)
        user_input = f"{user_input}\n\n[Here are grocery deals from Norwegian stores. Read them out naturally as speech, mention the product, price, and store. No formatting.]\n{deals}"
    elif needs_system(user_input):
        status = get_system_status()
        user_input = f"{user_input}\n\n[{status} Report this naturally as speech, no formatting.]"
    elif needs_search(user_input):
        search_results = web_search(user_input)
        if search_results:
            user_input = f"{user_input}\n\nUse the following web search results to give a specific, factual answer. Do not say 'check the website' — extract the answer from the results:\n{search_results}"
    elif needs_time(user_input):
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
        reply = ask_ollama(text)
        asyncio.run(speak(reply))

        if is_greeting(text):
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

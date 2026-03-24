from datetime import datetime
from ddgs import DDGS

SEARCH_KEYWORDS = ["search", "look up", "google", "what is", "who is", "when is", "where is",
                    "latest", "current", "today", "news", "price", "how much",
                    "what happened", "tell me about", "find out", "what are"]

TIME_KEYWORDS = ["time", "date", "what day", "what month", "what year", "clock"]


def needs_search(text):
    lower = text.lower()
    return any(kw in lower for kw in SEARCH_KEYWORDS)


def needs_time(text):
    lower = text.lower()
    return any(kw in lower for kw in TIME_KEYWORDS)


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


def get_current_time():
    return datetime.now().strftime("%A, %B %d, %Y %I:%M %p")


def fetch_news(max_results=5):
    print("📰 Fetching latest news...")
    try:
        results = DDGS().news("world news", max_results=max_results)
        formatted = "\n".join(f"- {r['title']}: {r['body']}" for r in results)
        print(f"📰 News:\n{formatted}")
        return formatted
    except Exception as e:
        print(f"⚠️ News fetch failed: {e}")
        return ""

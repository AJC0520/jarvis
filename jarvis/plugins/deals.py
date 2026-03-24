import os
import requests

KASSALAPP_API_KEY = os.getenv("KASSALAPP_API")
BASE_URL = "https://kassal.app/api/v1"

DEALS_KEYWORDS = ["deals", "tilbud", "mattilbud", "grocery", "cheap", "price", "billig",
                   "on sale", "offer", "dagligvare", "handle"]


def needs_deals(text):
    lower = text.lower()
    return any(kw in lower for kw in DEALS_KEYWORDS)


def search_deals(query, max_results=5):
    print(f"🛒 Searching deals for: {query}")
    try:
        headers = {"Authorization": f"Bearer {KASSALAPP_API_KEY}"}
        params = {
            "search": query,
            "sort": "price_asc",
            "unique": True,
            "size": max_results,
        }
        resp = requests.get(f"{BASE_URL}/products", headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json().get("data", [])

        if not data:
            return "No deals found for that search."

        lines = []
        for p in data:
            name = p.get("name", "Unknown")
            price = p.get("current_price")
            store = p.get("store", [{}])
            store_name = store[0].get("name", "Unknown store") if store else "Unknown store"
            weight = p.get("weight", "")
            unit = p.get("weight_unit", "")
            weight_str = f" ({weight}{unit})" if weight else ""

            price_str = f"{price:.2f} kr" if price else "price unknown"
            lines.append(f"{name}{weight_str}: {price_str} at {store_name}")

        formatted = "\n".join(lines)
        print(f"🛒 Deals:\n{formatted}")
        return formatted
    except Exception as e:
        print(f"⚠️ Deals search failed: {e}")
        return ""

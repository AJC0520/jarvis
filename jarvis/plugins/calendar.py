import os
from datetime import datetime, timedelta
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/calendar"]
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CREDENTIALS_FILE = os.path.join(ROOT_DIR, "credentials.json")
TOKEN_FILE = os.path.join(ROOT_DIR, "token.json")

CALENDAR_KEYWORDS = ["calendar", "schedule", "plan for today", "agenda", "meetings",
                      "appointments", "what do i have", "what's on", "my day", "my week",
                      "this week", "tomorrow", "next week"]

ADD_EVENT_KEYWORDS = ["add event", "create event", "schedule event", "new event",
                      "add meeting", "create meeting", "book", "set up a meeting",
                      "add to calendar", "put on calendar"]

WEEK_KEYWORDS = ["week", "this week", "next week", "my week"]
TOMORROW_KEYWORDS = ["tomorrow"]

DAY_NAMES = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
             "friday": 4, "saturday": 5, "sunday": 6}

TRIGGER_PHRASES_READ = tuple(CALENDAR_KEYWORDS)
TRIGGER_PHRASES_ADD = tuple(ADD_EVENT_KEYWORDS)
CAPABILITY_TAGS_READ = ("read_only",)
CAPABILITY_TAGS_ADD = ("side_effect",)
PRIORITY_READ = 88
PRIORITY_ADD = 96


def trigger_phrases_read():
    return TRIGGER_PHRASES_READ


def trigger_phrases_add():
    return TRIGGER_PHRASES_ADD


def capability_tags_read():
    return CAPABILITY_TAGS_READ


def capability_tags_add():
    return CAPABILITY_TAGS_ADD


def priority_read():
    return PRIORITY_READ


def priority_add():
    return PRIORITY_ADD


def can_handle_read(text):
    return needs_calendar(text)


def can_handle_add(text):
    return needs_add_event(text)


def needs_calendar(text):
    lower = text.lower()
    return any(kw in lower for kw in CALENDAR_KEYWORDS)


def needs_add_event(text):
    lower = text.lower()
    return any(kw in lower for kw in ADD_EVENT_KEYWORDS)


def _get_calendar_service():
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())
    return build("calendar", "v3", credentials=creds)


def _get_date_range(text):
    lower = text.lower()
    now = datetime.utcnow()
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    if any(kw in lower for kw in TOMORROW_KEYWORDS):
        start = start + timedelta(days=1)
        return start, start + timedelta(days=1), "tomorrow"
    elif "next week" in lower:
        days_until_monday = (7 - start.weekday()) % 7 or 7
        start = start + timedelta(days=days_until_monday)
        return start, start + timedelta(days=7), "next week"
    elif any(kw in lower for kw in WEEK_KEYWORDS):
        days_since_monday = start.weekday()
        start = start - timedelta(days=days_since_monday)
        return start, start + timedelta(days=7), "this week"
    else:
        for day_name, day_num in DAY_NAMES.items():
            if day_name in lower:
                days_ahead = (day_num - start.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7
                target = start + timedelta(days=days_ahead)
                return target, target + timedelta(days=1), day_name
        return start, start + timedelta(days=1), "today"


def get_events(text="today"):
    data = get_events_data(text)
    label = data["label"]

    if data["error"]:
        return ""

    events = data["events"]
    if not events:
        return f"No events scheduled for {label}."

    lines = []
    current_date = None
    for event in events:
        event_start = event["start"]
        summary = event.get("summary", "No title")

        if event.get("all_day"):
            dt = datetime.fromisoformat(event_start)
            date_str = dt.strftime("%A %B %d")
            if date_str != current_date:
                current_date = date_str
                lines.append(f"\n{date_str}:")
            lines.append(f"  All day - {summary}")
            continue

        parsed = datetime.fromisoformat(event_start.replace("Z", "+00:00"))
        date_str = parsed.strftime("%A %B %d")
        time_str = parsed.strftime("%I:%M %p")
        if date_str != current_date:
            current_date = date_str
            lines.append(f"\n{date_str}:")
        lines.append(f"  {time_str} - {summary}")

    return "\n".join(lines)


def get_events_data(text="today"):
    start, end, label = _get_date_range(text)
    print(f"📅 Fetching calendar for {label}...")

    payload = {
        "label": label,
        "events": [],
        "error": None,
    }

    try:
        service = _get_calendar_service()
        result = service.events().list(
            calendarId="primary",
            timeMin=start.isoformat() + "Z",
            timeMax=end.isoformat() + "Z",
            singleEvents=True,
            orderBy="startTime",
        ).execute()

        items = result.get("items", [])
        for event in items:
            start_raw = event.get("start", {}).get("dateTime", event.get("start", {}).get("date"))
            end_raw = event.get("end", {}).get("dateTime", event.get("end", {}).get("date"))
            if not start_raw:
                continue

            payload["events"].append({
                "summary": event.get("summary", "No title"),
                "start": start_raw,
                "end": end_raw,
                "all_day": "T" not in start_raw,
                "location": event.get("location", ""),
                "description": event.get("description", ""),
            })

    except Exception as e:
        print(f"⚠️ Calendar fetch failed: {e}")
        payload["error"] = str(e)

    return payload


def add_event(summary, date_str, start_time, end_time=None):
    print(f"📅 Adding event: {summary} on {date_str} at {start_time}")
    try:
        service = _get_calendar_service()

        start_dt = datetime.strptime(f"{date_str} {start_time}", "%Y-%m-%d %H:%M")
        if end_time:
            end_dt = datetime.strptime(f"{date_str} {end_time}", "%Y-%m-%d %H:%M")
        else:
            end_dt = start_dt + timedelta(hours=1)

        tz = os.getenv("TIMEZONE", "Europe/Oslo")
        event = {
            "summary": summary,
            "start": {"dateTime": start_dt.isoformat(), "timeZone": tz},
            "end": {"dateTime": end_dt.isoformat(), "timeZone": tz},
        }
        created = service.events().insert(calendarId="primary", body=event).execute()
        return f"Added '{summary}' on {date_str} at {start_time}"
    except Exception as e:
        print(f"⚠️ Failed to add event: {e}")
        return f"Failed to add event: {e}"

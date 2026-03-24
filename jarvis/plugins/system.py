import psutil
import platform

SYSTEM_KEYWORDS = ["system", "cpu", "ram", "memory", "disk", "pc", "computer",
                    "how's my pc", "system status", "performance"]

TRIGGER_PHRASES = tuple(SYSTEM_KEYWORDS)
CAPABILITY_TAGS = ("read_only",)
PRIORITY = 85


def trigger_phrases():
    return TRIGGER_PHRASES


def capability_tags():
    return CAPABILITY_TAGS


def priority():
    return PRIORITY


def can_handle(text):
    return needs_system(text)


def needs_system(text):
    lower = text.lower()
    return any(kw in lower for kw in SYSTEM_KEYWORDS)


def get_system_status():
    print("🖥️ Checking system status...")
    try:
        cpu = psutil.cpu_percent(interval=1)
        ram = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        boot = psutil.boot_time()
        uptime_seconds = int(__import__("time").time() - boot)
        hours, remainder = divmod(uptime_seconds, 3600)
        minutes, _ = divmod(remainder, 60)

        return (
            f"CPU usage: {cpu}%. "
            f"RAM: {ram.percent}% used ({ram.used // (1024**3)}GB of {ram.total // (1024**3)}GB). "
            f"Disk: {disk.percent}% used ({disk.used // (1024**3)}GB of {disk.total // (1024**3)}GB). "
            f"System uptime: {hours} hours and {minutes} minutes."
        )
    except Exception as e:
        print(f"⚠️ System check failed: {e}")
        return ""

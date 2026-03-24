import os
from playsound import playsound


ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
DEFAULT_INTRO_AUDIO = os.path.join(ROOT_DIR, "audio", "intro.mp3")


def _is_enabled() -> bool:
    value = os.getenv("JARVIS_ENABLE_INTRO", "1").strip().lower()
    return value in {"1", "true", "yes", "on"}


def run_startup_intro() -> None:
    """Play startup intro audio if enabled."""
    if not _is_enabled():
        return

    audio_path = os.getenv("JARVIS_INTRO_AUDIO", DEFAULT_INTRO_AUDIO).strip()
    if not audio_path:
        return

    if not os.path.isabs(audio_path):
        audio_path = os.path.join(ROOT_DIR, audio_path)

    if not os.path.exists(audio_path):
        print(f"⚠️ Intro audio not found: {audio_path}")
        return

    try:
        playsound(audio_path, block=True)
    except Exception as exc:
        # Intro should never block startup.
        print(f"⚠️ Intro skipped: {exc}")

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Tuple

from jarvis.plugins.calendar import (
    capability_tags_add,
    capability_tags_read,
    can_handle_add,
    can_handle_read,
    priority_add,
    priority_read,
    trigger_phrases_add,
    trigger_phrases_read,
)
from jarvis.plugins.lights import capability_tags as lights_capability_tags
from jarvis.plugins.lights import can_handle as lights_can_handle
from jarvis.plugins.lights import priority as lights_priority
from jarvis.plugins.lights import trigger_phrases as lights_trigger_phrases
from jarvis.plugins.search import capability_tags as search_capability_tags
from jarvis.plugins.search import can_handle as search_can_handle
from jarvis.plugins.search import priority as search_priority
from jarvis.plugins.search import trigger_phrases as search_trigger_phrases
from jarvis.plugins.system import capability_tags as system_capability_tags
from jarvis.plugins.system import can_handle as system_can_handle
from jarvis.plugins.system import priority as system_priority
from jarvis.plugins.system import trigger_phrases as system_trigger_phrases
from jarvis.plugins.vision import capability_tags as vision_capability_tags
from jarvis.plugins.vision import can_handle as vision_can_handle
from jarvis.plugins.vision import priority as vision_priority
from jarvis.plugins.vision import trigger_phrases as vision_trigger_phrases
from jarvis.plugins.weather import capability_tags as weather_capability_tags
from jarvis.plugins.weather import can_handle as weather_can_handle
from jarvis.plugins.weather import priority as weather_priority
from jarvis.plugins.weather import trigger_phrases as weather_trigger_phrases


@dataclass(frozen=True)
class PluginIntent:
    intent: str
    trigger_phrases: Tuple[str, ...]
    capability_tags: Tuple[str, ...]
    priority: int
    matcher: Callable[[str], bool]


class PluginRegistry:
    def __init__(self, intents: Iterable[PluginIntent]):
        self._intents = tuple(intents)

    def all(self) -> Tuple[PluginIntent, ...]:
        return self._intents

    def resolve_intent(self, text: str) -> Optional[str]:
        lower = text.lower()
        best_intent = None
        best_score = -1

        for spec in self._intents:
            matched_phrase = self._best_matching_phrase(lower, spec.trigger_phrases)
            phrase_score = len(matched_phrase) if matched_phrase else 0
            matcher_score = 10 if spec.matcher(text) else 0
            if phrase_score == 0 and matcher_score == 0:
                continue

            score = (spec.priority * 1000) + (phrase_score * 10) + matcher_score
            if score > best_score:
                best_score = score
                best_intent = spec.intent

        return best_intent

    @staticmethod
    def _best_matching_phrase(lower_text: str, trigger_phrases: Tuple[str, ...]) -> str:
        best = ""
        for phrase in trigger_phrases:
            candidate = phrase.lower().strip()
            if not candidate:
                continue
            if candidate in lower_text and len(candidate) > len(best):
                best = candidate
        return best


PLUGIN_REGISTRY = PluginRegistry(
    intents=(
        PluginIntent(
            intent="lights",
            trigger_phrases=lights_trigger_phrases(),
            capability_tags=lights_capability_tags(),
            priority=lights_priority(),
            matcher=lights_can_handle,
        ),
        PluginIntent(
            intent="calendar_add",
            trigger_phrases=trigger_phrases_add(),
            capability_tags=capability_tags_add(),
            priority=priority_add(),
            matcher=can_handle_add,
        ),
        PluginIntent(
            intent="calendar_read",
            trigger_phrases=trigger_phrases_read(),
            capability_tags=capability_tags_read(),
            priority=priority_read(),
            matcher=can_handle_read,
        ),
        PluginIntent(
            intent="weather",
            trigger_phrases=weather_trigger_phrases(),
            capability_tags=weather_capability_tags(),
            priority=weather_priority(),
            matcher=weather_can_handle,
        ),
        PluginIntent(
            intent="news",
            trigger_phrases=("news", "headlines", "latest news"),
            capability_tags=("read_only",),
            priority=87,
            matcher=lambda text: any(x in text.lower() for x in ("news", "headline")),
        ),
        PluginIntent(
            intent="system",
            trigger_phrases=system_trigger_phrases(),
            capability_tags=system_capability_tags(),
            priority=system_priority(),
            matcher=system_can_handle,
        ),
        PluginIntent(
            intent="vision",
            trigger_phrases=vision_trigger_phrases(),
            capability_tags=vision_capability_tags(),
            priority=vision_priority(),
            matcher=vision_can_handle,
        ),
        PluginIntent(
            intent="time",
            trigger_phrases=("time", "date", "clock", "what day", "what month", "what year"),
            capability_tags=("read_only",),
            priority=84,
            matcher=lambda text: any(x in text.lower() for x in ("time", "date", "clock")),
        ),
        PluginIntent(
            intent="search",
            trigger_phrases=search_trigger_phrases(),
            capability_tags=search_capability_tags(),
            priority=search_priority(),
            matcher=search_can_handle,
        ),
    )
)

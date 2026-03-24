import os
import json
import re
import ollama
from phue import Bridge

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "fotiecodes/jarvis")
HUE_BRIDGE_IP = os.getenv("HUE_BRIDGE_IP")
hue = Bridge(HUE_BRIDGE_IP)

LIGHT_KEYWORDS = [r"\blight\b", r"\blights\b", r"\blamp\b", r"\blamps\b", r"\bbright\b", r"\bdim\b", "turn on", "turn off"]

TRIGGER_PHRASES = tuple(LIGHT_KEYWORDS)
CAPABILITY_TAGS = ("side_effect",)
PRIORITY = 100


def trigger_phrases():
    return TRIGGER_PHRASES


def capability_tags():
    return CAPABILITY_TAGS


def priority():
    return PRIORITY


def can_handle(text):
    return needs_lights(text)

HUE_COLORS = {
    "red": (0, 254), "green": (25500, 254), "blue": (46920, 254),
    "yellow": (10920, 254), "orange": (6000, 254), "purple": (48000, 254),
    "pink": (56100, 254), "white": (14000, 254), "warm": (8000, 254),
    "cool": (34000, 254),
}

COLOR_ALIASES = {
    "violet": "purple",
    "magenta": "pink",
    "cyan": "cool",
    "teal": "cool",
}


def needs_lights(text):
    lower = text.lower()
    return any(re.search(kw, lower) for kw in LIGHT_KEYWORDS)


def _is_status_query(text):
    lower = text.lower()
    question_markers = [
        "are there",
        "which",
        "what",
        "status",
        "currently",
        "is any",
        "do i have",
    ]
    state_terms = ["on", "off", "turned on", "turned off"]
    return any(marker in lower for marker in question_markers) and any(term in lower for term in state_terms)


def _lights_status_summary(lights):
    on_lights = [name for name, light in lights.items() if getattr(light, "on", False)]
    off_lights = [name for name, light in lights.items() if not getattr(light, "on", False)]

    if on_lights:
        on_list = ", ".join(on_lights)
        return f"Yes. The following lights are on: {on_list}."

    if off_lights:
        return "No. All lights are currently off."

    return "I could not read the current light states."


def parse_light_command(text, light_names):
    colors = list(HUE_COLORS.keys())
    prompt = f"""The user said: "{text}"
Available lights: {light_names}
Available colors: {colors}

IMPORTANT: Only perform EXACTLY what the user asked for. Do NOT add extra actions for lights the user did not mention. If the user says "turn off the sofa light", only turn off that one light. Do not touch any other lights.

Parse this into a JSON list of actions. Each action has:
- "light": exact light name from the list (or "all" ONLY if the user said all lights)
- "action": one of "on", "off", "dim", "bright", "color", "brightness"
- "value": color name or brightness percentage (only if applicable, otherwise "")

Reply with ONLY the JSON array, nothing else. Example:
[{{"light": "gulv sofa", "action": "off", "value": ""}}]"""
    response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}])
    reply = response["message"]["content"].strip()
    match = re.search(r'\[.*\]', reply, re.DOTALL)
    if match:
        raw = match.group()
        raw = raw.replace("'", '"')
        raw = re.sub(r',\s*([}\]])', r'\1', raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            print(f"⚠️ Failed to parse LLM response: {raw}")
    return []


def _normalize_action(action):
    normalized = str(action or "").strip().lower()
    alias_map = {
        "turn_on": "on",
        "turn off": "off",
        "turn_on_light": "on",
        "turn_off_light": "off",
        "colour": "color",
        "set_color": "color",
        "set_colour": "color",
        "hue": "color",
    }
    return alias_map.get(normalized, normalized)


def _normalize_color(value):
    normalized = str(value or "").strip().lower()
    return COLOR_ALIASES.get(normalized, normalized)


def _explicit_off_requested(text):
    lower = text.lower()
    return bool(re.search(r"\b(turn|switch|set)\s+off\b|\boff\b", lower))


def _explicit_on_requested(text):
    lower = text.lower()
    return bool(re.search(r"\b(turn|switch|set)\s+on\b|\bon\b", lower))


def _direct_color_actions(text, light_names):
    lower = text.lower()
    color = None
    for name in list(HUE_COLORS.keys()) + list(COLOR_ALIASES.keys()):
        if re.search(rf"\b{re.escape(name)}\b", lower):
            color = _normalize_color(name)
            break

    if not color:
        return []

    # Only treat as a direct color command when wording suggests a color change intent.
    color_command = bool(
        re.search(r"\b(set|make|change|turn)\b", lower)
        or re.search(r"\bto\s+(red|green|blue|yellow|orange|purple|pink|white|warm|cool|violet|magenta|cyan|teal)\b", lower)
    )
    if not color_command:
        return []

    if re.search(r"\ball\s+lights?\b|\bthe\s+lights?\b|\blights\b", lower):
        return [{"light": "all", "action": "color", "value": color}]

    for light_name in light_names:
        if light_name.lower() in lower:
            return [{"light": light_name, "action": "color", "value": color}]

    return []


def _fallback_color_actions(text, light_names):
    lower = text.lower()
    color = None
    for name in list(HUE_COLORS.keys()) + list(COLOR_ALIASES.keys()):
        if re.search(rf"\b{re.escape(name)}\b", lower):
            color = _normalize_color(name)
            break

    if not color:
        return []

    if re.search(r"\ball\s+lights?\b", lower):
        target = "all"
    else:
        target = None
        for light_name in light_names:
            if light_name.lower() in lower:
                target = light_name
                break

    if not target:
        # If no exact light was named but user said "the lights", apply to all.
        if re.search(r"\bthe\s+lights?\b|\blights?\b", lower):
            target = "all"

    if not target:
        return []

    return [{"light": target, "action": "color", "value": color}]


def _sanitize_actions(actions, text, light_names):
    lower = text.lower()
    explicit_all = bool(re.search(r"\ball\s+lights?\b", lower))
    allow_off = _explicit_off_requested(text)
    allow_on = _explicit_on_requested(text)
    sanitized = []

    for act in actions:
        target = str(act.get("light", "")).strip()
        action = _normalize_action(act.get("action", ""))
        value = _normalize_color(act.get("value", ""))

        # Reinterpret common hallucination: light="blue", action="on" => color command.
        if target.lower() in HUE_COLORS and action in {"on", "color"}:
            action = "color"
            value = target.lower()
            target = "all" if "light" in lower else ""

        if target.lower() == "all" and not explicit_all and action in {"off", "on", "bright", "dim", "brightness"}:
            continue

        if action == "off" and not allow_off:
            continue
        if action == "on" and not allow_on and "on" not in lower:
            continue

        if action not in {"on", "off", "dim", "bright", "brightness", "color"}:
            continue

        if action == "color" and value not in HUE_COLORS:
            continue

        if target.lower() != "all" and target.lower() not in [n.lower() for n in light_names]:
            continue

        sanitized.append({"light": target or "all", "action": action, "value": value})

    return sanitized


def handle_lights(text):
    lights = hue.get_light_objects('name')
    light_names = list(lights.keys())
    print(f"💡 Available lights: {light_names}")

    if _is_status_query(text):
        status = _lights_status_summary(lights)
        print(f"💡 Status query: {status}")
        return status

    # Prefer deterministic color parsing for phrases like "set lights to blue".
    actions = _direct_color_actions(text, light_names)
    if not actions:
        actions = parse_light_command(text, light_names)
        actions = _sanitize_actions(actions, text, light_names)
    if not actions:
        actions = _fallback_color_actions(text, light_names)
    print(f"💡 Actions: {actions}")
    result_parts = []

    for act in actions:
        target = act.get("light", "all")
        action = _normalize_action(act.get("action", ""))
        value = _normalize_color(act.get("value", ""))

        targets = light_names if target == "all" else [n for n in light_names if n.lower() == target.lower()]

        for name in targets:
            light = lights[name]

            if action == "off":
                light.on = False
                result_parts.append(f"Turned off {name}")
            elif action == "on":
                light.on = True
                result_parts.append(f"Turned on {name}")
            elif action == "dim":
                light.on = True
                light.brightness = 64
                result_parts.append(f"Dimmed {name}")
            elif action == "bright":
                light.on = True
                light.brightness = 254
                result_parts.append(f"Set {name} to full brightness")
            elif action == "brightness":
                pct_text = re.sub(r"[^0-9]", "", str(value))
                pct = min(100, max(0, int(pct_text))) if pct_text else 0
                light.on = True
                light.brightness = int(pct * 254 / 100)
                result_parts.append(f"Set {name} to {pct}%")
            elif action == "color" and value in HUE_COLORS:
                hue_val, sat = HUE_COLORS[value]
                light.on = True
                light.hue = hue_val
                light.saturation = sat
                result_parts.append(f"Set {name} to {value}")

    action = "; ".join(result_parts) if result_parts else "No action taken"
    print(f"💡 {action}")
    return action

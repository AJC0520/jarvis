import os
import json
import re
import ollama
from phue import Bridge

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "fotiecodes/jarvis")
HUE_BRIDGE_IP = os.getenv("HUE_BRIDGE_IP")
hue = Bridge(HUE_BRIDGE_IP)

LIGHT_KEYWORDS = [r"\blight\b", r"\blights\b", r"\blamp\b", r"\blamps\b", r"\bbright\b", r"\bdim\b", "turn on", "turn off"]

HUE_COLORS = {
    "red": (0, 254), "green": (25500, 254), "blue": (46920, 254),
    "yellow": (10920, 254), "orange": (6000, 254), "purple": (48000, 254),
    "pink": (56100, 254), "white": (14000, 254), "warm": (8000, 254),
    "cool": (34000, 254),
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


def handle_lights(text):
    lights = hue.get_light_objects('name')
    light_names = list(lights.keys())
    print(f"💡 Available lights: {light_names}")

    if _is_status_query(text):
        status = _lights_status_summary(lights)
        print(f"💡 Status query: {status}")
        return status

    actions = parse_light_command(text, light_names)
    print(f"💡 Actions: {actions}")
    result_parts = []

    for act in actions:
        target = act.get("light", "all")
        action = act.get("action", "")
        value = act.get("value", "")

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
                pct = min(100, max(0, int(value)))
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

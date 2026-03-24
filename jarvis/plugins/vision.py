import cv2
import base64
import tempfile
import os
import ollama

VISION_MODEL = os.getenv("VISION_MODEL", "llava")
WEBCAM_INDEX = int(os.getenv("WEBCAM_INDEX", "0"))

VISION_KEYWORDS = [
    "camera",
    "webcam",
    "look at",
    "what do you see",
    "what am i holding",
    "identify",
    "recognize",
    "see",
]

TRIGGER_PHRASES = tuple(VISION_KEYWORDS)
CAPABILITY_TAGS = ("read_only",)
PRIORITY = 80


def trigger_phrases():
    return TRIGGER_PHRASES


def capability_tags():
    return CAPABILITY_TAGS


def priority():
    return PRIORITY


def can_handle(text):
    lower = text.lower()
    return any(keyword in lower for keyword in VISION_KEYWORDS)


def capture_frame():
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(tmp.name, frame)
    return tmp.name


def analyze_image(image_path, question="What am I holding? Identify the item briefly."):
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    response = ollama.chat(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": question,
            "images": [image_data],
        }],
    )
    return response["message"]["content"]


def see(question=None):
    print("📷 Capturing webcam frame...")
    image_path = capture_frame()
    if not image_path:
        return "I couldn't access the webcam."
    try:
        prompt = question or "What am I holding up? Identify the item briefly and clearly."
        print("🔍 Analyzing image...")
        result = analyze_image(image_path, prompt)
        return result
    finally:
        os.unlink(image_path)

# test_voice.py
from kokoro_onnx import Kokoro
import sounddevice as sd

import os
BASE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "voices")
kokoro = Kokoro(os.path.join(BASE, "kokoro-v1.0.onnx"), os.path.join(BASE, "voices-v1.0.bin"))

samples, sample_rate = kokoro.create(
    "Jarvis online. All systems operational.",
    voice="bm_daniel",
    speed=1.0,
    lang="en-us"
)

sd.play(samples, sample_rate)
sd.wait()

# test_voice.py
from kokoro_onnx import Kokoro
import sounddevice as sd

import os
BASE = os.path.dirname(__file__)
kokoro = Kokoro(os.path.join(BASE, "voices", "kokoro-v1.0.onnx"), os.path.join(BASE, "voices", "voices-v1.0.bin"))

samples, sample_rate = kokoro.create(
    "Jarvis online. All systems operational.",
    voice="bm_daniel",  # we'll change this
    speed=1.0,
    lang="en-us"
)

sd.play(samples, sample_rate)
sd.wait()
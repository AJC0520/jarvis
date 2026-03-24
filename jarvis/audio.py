import whisper
import pyaudio
import wave
import tempfile
import os
import asyncio
import threading
import struct
import math
from kokoro_onnx import Kokoro
import sounddevice as sd

SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 10
SILENCE_DURATION = 1.5

VOICES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "voices")
kokoro = Kokoro(os.path.join(VOICES_DIR, "kokoro-v1.0.onnx"), os.path.join(VOICES_DIR, "voices-v1.0.bin"))
whisper_model = whisper.load_model("base")
_speech_active_event = threading.Event()
_speech_lock = threading.Lock()
_speech_generation = 0


def rms(data):
    samples = struct.unpack(f"<{len(data)//2}h", data)
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def record_audio():
    print("🎤 Listening... (speak, then pause to finish)")
    chunk = 1024
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1,
                    rate=SAMPLE_RATE, input=True,
                    frames_per_buffer=chunk)
    frames = []
    silent_chunks = 0
    silence_limit = int(SILENCE_DURATION * SAMPLE_RATE / chunk)
    started = False

    while True:
        data = stream.read(chunk)
        frames.append(data)
        level = rms(data)
        print(f"\r  Noise level: {level:.0f} (threshold: {SILENCE_THRESHOLD})", end="", flush=True)

        if level >= SILENCE_THRESHOLD:
            started = True
            silent_chunks = 0
        elif started:
            silent_chunks += 1
            if silent_chunks >= silence_limit:
                break

    stream.stop_stream()
    stream.close()
    p.terminate()

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wf = wave.open(tmp.name, 'wb')
    wf.setnchannels(1)
    wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
    wf.setframerate(SAMPLE_RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    return tmp.name


def transcribe(audio_path):
    result = whisper_model.transcribe(audio_path)
    os.unlink(audio_path)
    return result["text"].strip()


async def speak(text):
    global _speech_generation
    print(f"🤖 JARVIS: {text}")
    with _speech_lock:
        _speech_generation += 1
        generation = _speech_generation
    _speech_active_event.set()
    stream = kokoro.create_stream(
        text,
        voice="bm_george",
        speed=1.0,
        lang="en-us",
    )
    try:
        async for samples, sample_rate in stream:
            with _speech_lock:
                still_current = generation == _speech_generation
            if not still_current:
                break
            sd.play(samples, sample_rate)
            sd.wait()
            with _speech_lock:
                still_current = generation == _speech_generation
            if not still_current:
                break
    finally:
        sd.stop()
        with _speech_lock:
            if generation == _speech_generation:
                _speech_active_event.clear()


def stop_speaking():
    global _speech_generation
    with _speech_lock:
        _speech_generation += 1
    _speech_active_event.clear()
    sd.stop()


def is_speaking():
    return _speech_active_event.is_set()

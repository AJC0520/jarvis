import whisper
import ollama
import pyaudio
import wave
import tempfile
import os
import asyncio
from kokoro_onnx import Kokoro
import sounddevice as sd

# CONFIG
OLLAMA_MODEL = "fotiecodes/jarvis"
RECORD_SECONDS = 5
SAMPLE_RATE = 16000
BASE_DIR = os.path.dirname(__file__)
kokoro = Kokoro(os.path.join(BASE_DIR, "voices", "kokoro-v1.0.onnx"), os.path.join(BASE_DIR, "voices", "voices-v1.0.bin"))

SYSTEM_PROMPT = """You are JARVIS, a helpful AI assistant. 
Keep responses short and conversational — you are speaking out loud, not writing.
No bullet points, no markdown, just natural speech. Use "Sir" when speaking to me."""

whisper_model = whisper.load_model("base")
conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

def record_audio():
    print("🎤 Listening...")
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1,
                    rate=SAMPLE_RATE, input=True,
                    frames_per_buffer=1024)
    frames = []
    for _ in range(0, int(SAMPLE_RATE / 1024 * RECORD_SECONDS)):
        frames.append(stream.read(1024))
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

def ask_ollama(user_input):
    conversation.append({"role": "user", "content": user_input})
    response = ollama.chat(model=OLLAMA_MODEL, messages=conversation)
    reply = response["message"]["content"]
    conversation.append({"role": "assistant", "content": reply})
    return reply

async def speak(text):
    print(f"🤖 JARVIS: {text}")
    stream = kokoro.create_stream(
        text,
        voice="bm_george",
        speed=1.0,
        lang="en-us",
    )
    async for samples, sample_rate in stream:
        sd.play(samples, sample_rate)
        sd.wait()

# Main loop
print("JARVIS is ready. Press Enter to speak, Ctrl+C to quit.")
while True:
    input("\n[Press Enter to speak]")
    audio = record_audio()
    text = transcribe(audio)
    print(f"🗣 You: {text}")
    if not text:
        continue
    reply = ask_ollama(text)
    asyncio.run(speak(reply))
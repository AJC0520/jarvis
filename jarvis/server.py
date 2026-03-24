import os
import json
import asyncio
import tempfile
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()

from jarvis.main import classify_intent, ask_ollama_with_intent
from jarvis.audio import speak, transcribe
from jarvis.plugins.search import fetch_news
from jarvis.plugins.system import get_system_status

app = FastAPI()

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


async def _transcribe_audio(audio_bytes):
    """Save audio bytes to a temp file and transcribe with Whisper."""
    tmp = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
    tmp.write(audio_bytes)
    tmp.close()
    text = await asyncio.to_thread(transcribe, tmp.name)
    return text


async def _process_text(websocket, text, last_intent):
    """Classify intent, get response, speak, and return new last_intent."""
    # News follow-up after greeting
    if last_intent == "greeting" and any(
        w in text.lower() for w in ["yes", "yeah", "sure", "please", "yep"]
    ):
        await websocket.send_json({"type": "processing", "active": True})
        await websocket.send_json({"type": "intent", "intent": "news"})

        news = await asyncio.to_thread(fetch_news)
        if news:
            from jarvis.main import conversation, OLLAMA_MODEL
            import ollama as ollama_client

            conversation.append({
                "role": "user",
                "content": (
                    "[Here are today's news headlines. Read them out naturally "
                    "as speech, one sentence each, no bullet points, no asterisks, "
                    "no markdown, no formatting. Just speak them.]\n" + news
                ),
            })
            response = await asyncio.to_thread(
                ollama_client.chat,
                model=OLLAMA_MODEL,
                messages=conversation,
            )
            news_reply = response["message"]["content"]
            conversation.append({"role": "assistant", "content": news_reply})

            await websocket.send_json({
                "type": "response",
                "text": news_reply,
                "intent": "news",
            })
            await websocket.send_json({"type": "processing", "active": False})
            await speak(news_reply)
        else:
            fallback = "Sorry Sir, I could not fetch the latest news right now. Please try again in a moment."
            await websocket.send_json({
                "type": "response",
                "text": fallback,
                "intent": "news",
            })
            await websocket.send_json({"type": "processing", "active": False})
            await speak(fallback)

        return "news"

    await websocket.send_json({"type": "processing", "active": True})

    intent = await asyncio.to_thread(classify_intent, text)
    await websocket.send_json({"type": "intent", "intent": intent})

    reply = await asyncio.to_thread(ask_ollama_with_intent, text, intent)
    await websocket.send_json({
        "type": "response",
        "text": reply,
        "intent": intent,
    })

    await websocket.send_json({"type": "processing", "active": False})
    await speak(reply)

    return intent


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    last_intent = None

    try:
        while True:
            message = await websocket.receive()

            # Binary message = audio from microphone
            if "bytes" in message and message["bytes"]:
                audio_bytes = message["bytes"]
                await websocket.send_json({"type": "processing", "active": True})

                text = await _transcribe_audio(audio_bytes)
                if not text:
                    await websocket.send_json({"type": "processing", "active": False})
                    continue

                await websocket.send_json({"type": "transcription", "text": text})
                last_intent = await _process_text(websocket, text, last_intent)

            # Text message = typed input
            elif "text" in message and message["text"]:
                data = json.loads(message["text"])
                text = data.get("text", "").strip()
                if not text:
                    continue

                last_intent = await _process_text(websocket, text, last_intent)

    except WebSocketDisconnect:
        pass

"""Gemini speech for public interview prompts. Return mono PCM at 24 kHz."""
import base64
import io
import os
import wave

MODEL = "gemini-3.8-flash-lite-tts"
VOICE = "Kore"


async def synthesize(http, text, *, voice=VOICE, style="Warm, conversational Kinshasa Lingala. Speak clearly and naturally."):
    response = await http.post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={"model": MODEL, "store": False,
              "input": [{"type": "user_input", "content": [{"type": "text", "text": text,
                         "annotations": [{"type": "speech_metadata", "style": style}]}]}],
              "response_format": {"type": "audio"},
              "generation_config": {"speech_config": [{"voice": voice}]}},
        timeout=30)
    response.raise_for_status()
    data = next(part["data"] for step in response.json()["steps"] if step["type"] == "model_output"
                for part in step["content"] if part["type"] == "audio")
    with wave.open(io.BytesIO(base64.b64decode(data))) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24000):
            raise ValueError("Unsupported Gemini audio format")
        return f.readframes(f.getnframes())

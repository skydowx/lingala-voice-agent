"""Transcribe one VAD-delimited utterance with Gemini."""
import asyncio
import base64
import httpx
import os
from loguru import logger
from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.utils.time import time_now_iso8601


async def transcribe(http, audio):
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    response = await http.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"parts": [
            {"text": "Transcribe this single spoken utterance verbatim in Kinshasa Lingala and/or French. "
                     "This is a vaccine interview. Possible vocabulary: mangwele, centre ya santé, mosika, bisi, libota. "
                     "Only write what you hear. Keep code switching, negation and corrections. Write numbers in digits. "
                     "Do not translate, answer or explain. For silence or unclear speech return only [unclear]."},
            {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(audio).decode()}}
        ]}], "generationConfig": {"temperature": 0, "maxOutputTokens": 512}},
        timeout=12)
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][-1]["text"].strip()


class GeminiSTT(SegmentedSTTService):
    """Pipecat supplies a complete WAV with pre-roll on each speech stop."""

    def __init__(self, http):
        super().__init__(settings=STTSettings(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), language=None))
        self.http = http

    async def run_stt(self, audio):
        try:
            try:
                text = await asyncio.wait_for(transcribe(self.http, audio), 5)
            except (TimeoutError, httpx.TransportError):
                logger.warning("Retrying delayed speech recognition once")
                text = await asyncio.wait_for(transcribe(self.http, audio), 7)
        except Exception as error:
            logger.warning("Transcription failed: {}", type(error).__name__)
            text = "[unclear]"
        yield TranscriptionFrame(text or "[unclear]", "", time_now_iso8601())

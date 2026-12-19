"""Optional second transcription for the record. Never controls the dialogue."""
import asyncio
import io
import wave

from agent.interview import normalize


class AudioReview:
    def __init__(self, http, call, transcribe):
        self.transcribe = transcribe
        self.http = http
        self.call = call
        self.pcm = bytearray()
        self.active = False
        self.jobs = set()

    def feed(self, audio):
        if not self.call.adult or self.call.phase == "done":
            return
        self.pcm.extend(audio)
        # Mono PCM16 at 16 kHz. Keep a short lead-in for the VAD onset delay.
        limit = 32000 * 30 if self.active else 9600
        if len(self.pcm) > limit:
            del self.pcm[:-limit]

    def start(self):
        self.active = bool(self.call.adult)

    def take(self):
        data = bytes(self.pcm) if self.active else b""
        self.active = False
        self.pcm.clear()
        return data

    def submit(self, turn, data):
        if not data or not self.call.adult or self.call.outcome == "withdrawn":
            return
        job = asyncio.create_task(self.check(turn, data))
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)

    async def check(self, turn, data):
        start = self.call.now()
        try:
            stream = io.BytesIO()
            with wave.open(stream, "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(data)
            text = await asyncio.wait_for(self.transcribe(self.http, stream.getvalue()), 8)
            if not text or text == "[unclear]" or self.call.outcome == "withdrawn":
                return
            turn["second_pass"] = {
                "provider": "gemini", "text": text, "ms": self.call.now() - start,
                "disagrees": normalize(text) != normalize(turn["caller"]["text"]),
            }
        except Exception:
            turn["second_pass"] = {"provider": "gemini", "unavailable": True}

    async def close(self):
        self.take()
        if self.jobs and self.call.outcome == "completed":
            await asyncio.wait(self.jobs.copy(), timeout=2)
        for job in self.jobs:
            job.cancel()
        await asyncio.gather(*self.jobs, return_exceptions=True)

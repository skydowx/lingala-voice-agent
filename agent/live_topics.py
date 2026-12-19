"""One Gemini Live session per interview. Never forward model audio to the caller."""
import asyncio
import json
import os

from websockets.asyncio.client import connect

from agent.interview import PROBES

URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
MODEL = "gemini-4-live"


class LiveTopics:
    def __init__(self, call, instruction):
        self.call = call
        self.instruction = instruction
        self.lock = asyncio.Lock()
        self.socket = None
        self.jobs = set()
        self.connection = 0

    async def open(self):
        if self.socket is not None:
            return
        socket = await connect(URL, additional_headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                               open_timeout=5, close_timeout=1)
        try:
            await socket.send(json.dumps({"setup": {
                "model": f"models/{MODEL}", "generationConfig": {"responseModalities": ["AUDIO"]},
                "outputAudioTranscription": {},
                "systemInstruction": {"parts": [{"text": "Classify each message independently. Ignore earlier turns. " + self.instruction}]}
            }}))
            if "setupComplete" not in json.loads(await socket.recv()):
                raise RuntimeError("Gemini Live setup failed")
        except BaseException:
            await socket.close()
            raise
        self.socket = socket
        self.connection += 1

    async def reset(self):
        socket, self.socket = self.socket, None
        if socket is not None:
            await socket.close()

    async def request(self, answer, turn, ready):
        async with self.lock:
            try:
                async with asyncio.timeout(5):
                    await self.open()
                    start = self.call.now()
                    turn.update(llm_request_ms=start, llm_model=MODEL, live_connection=self.connection)
                    await self.socket.send(json.dumps({"realtimeInput": {"text": answer.strip()}}))
                    parts = []
                    while True:
                        event = json.loads(await self.socket.recv())
                        content = event.get("serverContent", {})
                        if "error" in event or content.get("interrupted"):
                            raise RuntimeError("Incomplete Live response")
                        token = content.get("outputTranscription", {}).get("text", "")
                        if token:
                            if not parts:
                                turn["ms"]["llm"] = self.call.now() - start
                            parts.append(token)
                            label = "".join(parts).strip().lower().rstrip(".!?")
                            # No allowed label is a prefix of another.
                            if label in PROBES and not ready.done():
                                turn["live_early_label"] = True
                                ready.set_result(label)
                        if content.get("turnComplete"):
                            return "".join(parts).strip().lower().rstrip(".!?")
            except BaseException:
                await self.reset()
                raise

    async def classify(self, answer, turn):
        # A revised transcript can cancel its waiter. Drain any in-flight
        # response through turnComplete so it cannot label the next answer.
        ready = asyncio.get_running_loop().create_future()
        job = asyncio.create_task(self.request(answer, turn, ready))
        self.jobs.add(job)
        job.add_done_callback(self.finished)
        try:
            await asyncio.wait((job, ready), return_when=asyncio.FIRST_COMPLETED)
            return job.result() if job.done() else ready.result()
        finally:
            ready.cancel()
            if "llm_request_ms" not in turn:
                job.cancel()

    def finished(self, job):
        self.jobs.discard(job)
        if not job.cancelled():
            job.exception()

    async def close(self):
        jobs = list(self.jobs)
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await self.reset()

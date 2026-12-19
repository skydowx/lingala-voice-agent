"""Exercise real Pipecat queues without a microphone, network calls to AI services or keys."""
import asyncio
from pathlib import Path
from pipecat.transports.base_output import BaseOutputTransport
from bot import (Interview, Dialogue, Playback, Pipeline, PipelineTask, PipelineParams,
                 PipelineRunner, TransportParams, TranscriptionFrame, RATE,
                 VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)


class Sink(BaseOutputTransport):
    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self.ready = True

    async def write_audio_frame(self, frame):
        await asyncio.sleep(0.02)
        return True


class FakeServices:
    def __init__(self, call):
        self.call = call

    async def classify(self, answer, turn):
        start = self.call.now()
        await asyncio.sleep(0.03)
        turn["ms"]["llm"] = self.call.now() - start
        return "family" if "libota" in answer else "travel"

    async def audio(self, text):
        await asyncio.sleep(0.02)
        yield bytes(1921)
        yield bytes(7679)


async def replay():
    call = Interview(source="simulated: scripted text, mock providers, silent PCM, local sink")
    dialogue = Dialogue(call, FakeServices(call))
    sink = Sink(TransportParams(audio_out_enabled=True))
    task = PipelineTask(Pipeline([dialogue, sink, Playback(call)]),
                        params=PipelineParams(audio_out_sample_rate=RATE), enable_rtvi=False)

    async def until(predicate):
        async with asyncio.timeout(5):
            while not predicate():
                await asyncio.sleep(0.005)

    async def drive():
        await until(lambda: getattr(sink, "ready", False))
        dialogue.start_response()
        for i, text in enumerate(["Nandimi.", "J’ai 24 ans.", "Nazali na mitungisi.",
                                  "Non, je voulais dire le trajet. Ezali mosika.",
                                  "Nasengeli kozwa bisi mibale.", "Makanisi ya libota na ngai.",
                                  "Balobi natuna monganga."]):
            await until(lambda: len(call.turns) > i)
            if i == 3:
                await until(lambda: "at_ms" in call.turns[i].get("agent", {}))
            else:
                await until(lambda: call.turns[i]["status"] == "complete")
            await task.queue_frame(VADUserStartedSpeakingFrame(start_secs=0.1))
            await asyncio.sleep(0.04)
            await task.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.01))
            await asyncio.sleep(0.04)
            await task.queue_frame(TranscriptionFrame(text, "test", ""))
        await until(lambda: call.outcome == "completed")

    async with asyncio.timeout(12):
        await asyncio.gather(PipelineRunner(handle_sigint=False).run(task), drive())
    result = call.record()
    assert result["transcript"][3]["status"] == "interrupted"
    assert result["answers"]["perception"]["turn_id"] == 5
    assert "Nzela" in call.turns[4]["agent"]["planned_text"]
    assert all(v["n"] for v in result["latency_ms"].values())
    assert result["latency_ms"]["voice_to_voice"]["n"] == 6
    assert result["latency_ms"]["llm"]["n"] == 3
    assert [t["id"] for t in call.turns if t.get("tts_prepared")] == [2, 3, 6, 8]
    assert call.turns[5]["route"] == "fixed"
    return call


if __name__ == "__main__":
    call = asyncio.run(replay())
    call.save(Path("calls") / "simulated.json")
    print("Passed. Simulated record in calls/simulated.json")

"""Paid integration check. Run with seven mono 24 kHz PCM16 inputs in calls/."""
import asyncio
import argparse
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path
import wave
import httpx

import av
import numpy as np
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from bot import bot, Interview
from pipecat.runner.types import SmallWebRTCRunnerArguments
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from benchmarks.score_probes import CASES, evaluate
from agent.voice import synthesize


class Caller(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        self.pending = b""
        self.sent = bytearray()

    async def recv(self):
        tick = await super().recv()
        data, self.pending = self.pending[:960].ljust(960, b'\0'), self.pending[960:]
        self.sent.extend(data)
        frame = av.AudioFrame(format="s16", layout="mono", samples=480)
        frame.planes[0].update(data)
        frame.sample_rate = 24000
        frame.time_base = Fraction(1, 24000)
        frame.pts = tick.pts * 3
        return frame


SCRIPT = [
    "Oui, je consens.",
    "J'ai vingt-quatre ans.",
    "Nazali na mitungisi mpo na mangwele.",
    "Non, je voulais dire le trajet, centre ya santé ezali mosika.",
    "Nasengeli kozwa bisi mibale.",
    "Makanisi ya libota na ngai.",
    "Balobi natuna monganga.",
]


async def caller_clips(case):
    Path("calls").mkdir(exist_ok=True)
    clips = []
    async with httpx.AsyncClient(timeout=40) as http:
        script = SCRIPT.copy()
        if case:
            script[2], script[5] = [text for text, _ in CASES[case]]
        for i, text in enumerate(script):
            if case and i == 3:
                clips.append(None)
                continue
            path = Path(f"calls/{i}.pcm")
            if text != SCRIPT[i]:
                path = Path("calls") / (hashlib.sha256(text.encode()).hexdigest() + ".pcm")
            if not path.exists():
                data = await synthesize(http, text, voice="Puck",
                                        style="A conversational mix of Kinshasa Lingala and French.")
                if not data:
                    raise RuntimeError("No caller audio")
                path.write_bytes(data)
            clips.append(path.read_bytes())
    return clips


async def main(case=None):
    clips = await caller_clips(case)
    provider = os.getenv("STT_PROVIDER", "gladia")
    call = Interview(source=f"live WebRTC, synthetic caller, {provider} STT")
    call.source += ", " + os.getenv("TTS_PROVIDER", "gemini") + " TTS"
    caller = Caller()
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    peer.addTrack(caller)
    peer.createDataChannel("chat")
    server = SmallWebRTCConnection(ice_servers=[])
    await peer.setLocalDescription(await peer.createOffer())
    await server.initialize(peer.localDescription.sdp, "offer")
    answer = server.get_answer()
    await peer.setRemoteDescription(RTCSessionDescription(answer["sdp"], "answer"))
    remote = peer.getReceivers()[0].track
    received = bytearray()
    voiced = []

    async def listen():
        try:
            while True:
                frame = await remote.recv()
                mono = frame.to_ndarray().reshape(-1, 2)[:, 0][::2]
                received.extend(mono.tobytes())
                if np.max(np.abs(mono)) > 450:
                    voiced.append(call.now())
        except MediaStreamError:
            pass

    session = asyncio.create_task(bot(SmallWebRTCRunnerArguments(webrtc_connection=server), interview=call))
    reader = asyncio.create_task(listen())

    async def until(fn):
        async with asyncio.timeout(45):
            while not fn():
                if session.done():
                    await session
                    raise RuntimeError(call.outcome)
                await asyncio.sleep(.02)

    try:
        index = 0
        sent = []
        for i, data in enumerate(clips):
            if data is None:
                continue
            await until(lambda: len(call.turns) > index)
            turn = call.turns[index]
            await until(lambda: "at_ms" in turn.get("agent", {}))
            if turn.get("stt_unclear"):
                await until(lambda: turn["status"] == "complete")
                await asyncio.sleep(.4)
                caller.pending = clips[i-1]
                index += 1
                await until(lambda: len(call.turns) > index)
                turn = call.turns[index]
                await until(lambda: "at_ms" in turn.get("agent", {}))
                assert not turn.get("stt_unclear"), "Recognition failed twice"
            sent.append(turn)
            index += 1
            print("REPLY", turn, flush=True)
            if i == 3:
                await until(lambda: voiced and voiced[-1] > turn["agent"]["at_ms"] + 600)
                assert turn["status"] == "pending"
                start = call.now()
            else:
                await until(lambda: turn["status"] == "complete")
                await asyncio.sleep(.4)
            caller.pending = data
            if i == 3:
                await until(lambda: turn["status"] == "interrupted")
                await asyncio.sleep(.7)
                turn["interrupt_to_quiet_ms"] = voiced[-1] - start
                print("Interruption to quiet (ms)", turn["interrupt_to_quiet_ms"], flush=True)
                assert 0 <= voiced[-1] - start < 1000
        await until(lambda: len(call.turns) > index)
        last = call.turns[index]
        await until(lambda: "at_ms" in last.get("agent", {}))
        if last.get("stt_unclear"):
            await until(lambda: last["status"] == "complete")
            await asyncio.sleep(.4)
            caller.pending = clips[-1]
        await asyncio.wait_for(session, 45)
        print("RESULT", call.record(), flush=True)
        if case:
            assert call.outcome == "completed"
            record = call.record()
            Path(f"calls/{case}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
            results = evaluate(record, case)
            if os.getenv("GEMINI_LIVE_TOPICS") == "1":
                from agent.live_topics import MODEL
                assert all(t.get("llm_model") == MODEL and t.get("live_connection") == 1
                           for t, _ in results), "Expected a single persistent Live connection"
            assert all(ok for _, ok in results), "Unexpected follow-up"
            return
        assert call.outcome == "completed" and sent[4]["corrects"] == sent[3]["id"]
        assert sent[4].get("topic") == "travel"
        assert sent[5].get("topic") == "travel"
        assert sent[6].get("topic") == "family"
        assert call.record()["latency_ms"]["llm"]["n"] >= 3
    finally:
        await peer.close()
        if not session.done():
            session.cancel()
        reader.cancel()
        await asyncio.gather(reader,session,return_exceptions=True)
        for name, audio in (("agent",received),("caller",caller.sent)):
            with wave.open(f"calls/{case or provider}-{name}.wav","wb") as f:
                f.setparams((1,2,24000,0,"NONE",""))
                f.writeframes(audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    asyncio.run(main(parser.parse_args().case))

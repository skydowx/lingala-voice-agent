"""Synthetic-only paired WebRTC benchmark. Uses paid Gladia and Gemini services."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from benchmarks.live_check import (Caller, RTCConfiguration, RTCPeerConnection, SmallWebRTCConnection,
                        RTCSessionDescription, SmallWebRTCRunnerArguments, MediaStreamError)
from bot import bot, Dialogue
from agent.interview import Interview, PROBES
from agent.prepare_probes import probe_path
from benchmarks.score_probes import CASES
from benchmarks.score_benchmark import MODELS

CASES4 = [item for pair in CASES.values() for item in pair]



class BenchCall(Interview):
    """Bypass the fixed interview script only for synthetic clips."""
    def __init__(self, count=8):
        self.count = count
        super().__init__(source="synthetic paired WebRTC benchmark")
        self.phase = "perception"
        self.adult = self.consent = True

    async def respond(self, turn, generate):
        if "caller" not in turn:
            return PROBES["other"]  # cached warm-up, excluded
        reply = await generate(turn["caller"]["text"], turn)
        if turn["id"] == self.count + 1:
            self.finish("completed")
        return reply


class BenchDialogue(Dialogue):
    def __init__(self, call, providers):
        super().__init__(call, providers)
        call.dialogue = self


def paired_trials(index):
    for pos in range(4):
        text, expected = CASES4[(pos + index) % 4]
        pcm = (Path("calls") / (hashlib.sha256(text.encode()).hexdigest() + ".pcm")).read_bytes()
        for slot in range(2):
            yield pos, slot, (pos + slot) % 2, expected, pcm


async def block(index, root, trials=None):
    trials = list(paired_trials(index)) if trials is None else trials
    call = BenchCall(len(trials))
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

    async def listen():
        try:
            while True:
                await remote.recv()
        except MediaStreamError:
            pass

    reader = asyncio.create_task(listen())
    session = asyncio.create_task(bot(SmallWebRTCRunnerArguments(webrtc_connection=server), interview=call))
    async def wait_reply(n):
        async with asyncio.timeout(50):
            while len(call.turns) < n or call.turns[n-1]["status"] == "pending":
                if session.done():
                    await session
                    raise RuntimeError(call.outcome)
                await asyncio.sleep(.02)
            assert len(call.turns) == n and call.turns[-1]["status"] == "complete"
            return call.turns[-1]

    live = None
    try:
        await wait_reply(1)
        providers = call.dialogue.providers
        live = providers.live
        if not live:
            raise RuntimeError("No Live connection")
        rows = []
        for pos, slot, which, expected, pcm in trials:
            providers.live = None if which else live
            await asyncio.sleep(.4)
            assert not caller.pending and len(call.turns) == 1 + len(rows)
            queued_ms = call.now()
            caller.pending = pcm
            turn = await wait_reply(2 + len(rows))
            row = dict(queued_ms=queued_ms, clip_ms=len(pcm)//48, block=index, position=pos, slot=slot, model=MODELS[which],
                       audio_sha256=hashlib.sha256(pcm).hexdigest(), expected=expected, turn=turn)
            rows.append(row)
            (root / f"block-{index}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
            print("TURN", index, pos, slot, expected, MODELS[which], turn.get("model_topic"), turn["ms"], flush=True)
        await asyncio.wait_for(session, 45)
        assert call.outcome == "completed"
    finally:
        if live:
            call.dialogue.providers.live = live
        await peer.close()
        reader.cancel()
        if not session.done():
            session.cancel()
        await asyncio.gather(reader, session, return_exceptions=True)
        if live:
            await live.close()


async def main(root):
    if not all(probe_path(p).is_file() for p in PROBES.values()):
        raise RuntimeError("Run prepare_probes.py first")
    for text, _ in CASES4:
        path = Path("calls") / (hashlib.sha256(text.encode()).hexdigest() + ".pcm")
        if not path.is_file():
            raise RuntimeError("Populate the caller cache with live_check.py --case contrast and --case sources")
    root.mkdir(parents=True, exist_ok=False)
    with patch.dict(os.environ, GEMINI_LIVE_TOPICS="1", GEMINI_MODEL=MODELS[1], STT_PROVIDER="gladia"), patch("bot.Dialogue", BenchDialogue):
        for index in range(4):
            await block(index, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("calls/paired"),
                        help="New directory for the four block records")
    asyncio.run(main(parser.parse_args().output))

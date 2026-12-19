"""Verify the turn boundary and provisional inference contract offline."""
import asyncio
import os
from unittest.mock import AsyncMock, Mock, patch

from bot import (Dialogue, EarlyGladia, GladiaSTTService, recognition,
                 FrameDirection, FrameProcessor, InterimTranscriptionFrame,
                 TranscriptionFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)
from agent.interview import Interview, PROBES


async def verify():
    with patch.dict(os.environ, {"GLADIA_API_KEY": "fake", "GEMINI_LIVE_TOPICS": "1"}, clear=True):
        stt = recognition(None)
        assert isinstance(stt, EarlyGladia)
        socket = AsyncMock()
        with patch.object(stt, "_get_websocket", return_value=socket):
            frame = VADUserStoppedSpeakingFrame(stop_secs=0.0)
            await stt._handle_vad_user_stopped_speaking(frame)
            socket.send.assert_not_called()
            stt._connection_active = True
            await stt._handle_vad_user_stopped_speaking(frame)
            socket.send.assert_awaited_once_with('{"type":"finalize"}')
        os.environ["OVERLAP_TURNS"] = "0"
        assert type(recognition(None)) is GladiaSTTService

    call = Interview()
    services = Mock()
    services.classify = AsyncMock(side_effect=["travel", "cost", "family"])
    agent = Dialogue(call, services)
    agent.overlap = True
    agent.push_frame = AsyncMock()
    agent.speak = AsyncMock()
    async def send(frame, at):
        call.now = lambda: at
        await agent.process_frame(frame, FrameDirection.DOWNSTREAM)

    start = lambda: VADUserStartedSpeakingFrame(start_secs=.12)
    stop = lambda: VADUserStoppedSpeakingFrame(stop_secs=.32)
    with patch.object(FrameProcessor, "process_frame", AsyncMock()):
        await send(start(), 100)
        await send(InterimTranscriptionFrame("Je fais confiance à ma famille", "a", ""), 200)
        assert agent.debounce is None
        call.adult = call.consent = True
        call.phase = "perception"
        draft = "Ce n'est pas le prix, c'est le trajet"
        await send(InterimTranscriptionFrame(draft, "a", ""), 1300)
        await agent.debounce
        await agent.preview[2]
        assert not call.turns
        await send(stop(), 2300)
        await send(TranscriptionFrame(draft, "a", ""), 2520)
        assert agent.hold
        await send(start(), 2600)
        assert agent.hold is None and not call.turns and agent.preview is None
        await send(stop(), 4600)
        await send(TranscriptionFrame("Non, en fait c'est le prix", "a", ""), 5180)
        await agent.hold
        turn = call.turns[-1]
        assert turn["stt_segments"] == 2 and len(call.turns) == 1
        assert await agent.probe(turn["caller"]["text"], turn) == PROBES["cost"]
        assert "anticipated" not in turn
        turn["status"] = "complete"

        await send(start(), 6100)
        await send(TranscriptionFrame("Ce ne sont pas les voisins", "a", ""), 7200)
        await send(InterimTranscriptionFrame("C'est surtout ma famille", "a", ""), 8000)
        await agent.debounce
        await agent.preview[2]
        assert "voisins" in services.classify.call_args.args[0]
        await send(stop(), 9600)
        await send(TranscriptionFrame("C'est surtout ma famille qui influence mes choix", "a", ""), 10100)
        await agent.hold
        t = call.turns[-1]
        assert await agent.probe(t["caller"]["text"], t) == PROBES["family"]
        assert t["anticipated"] and not t["interim_matched"]
        assert services.classify.await_count == 3
        await agent.shutdown()
    print("Screening, resumed speech, correction, multi-clause anticipation and final-only commit passed.")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(verify(), 5))

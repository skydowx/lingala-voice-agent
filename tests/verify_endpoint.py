"""Exercise fragmented Gladia finals without keys or audio devices."""
import asyncio
from unittest.mock import AsyncMock, Mock, patch

from bot import (Dialogue, Interview, FrameDirection, FrameProcessor, TranscriptionFrame,
                 VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)


async def check():
    call = Interview()
    dialogue = Dialogue(call, Mock())
    dialogue.push_frame = AsyncMock()
    dialogue.speak = AsyncMock()
    async def send(frame, at):
        call.now = lambda: at
        await dialogue.process_frame(frame, FrameDirection.DOWNSTREAM)

    with patch.object(FrameProcessor, "process_frame", AsyncMock()):
        await send(VADUserStartedSpeakingFrame(start_secs=.12), 120)
        await send(TranscriptionFrame("Oui", "a", ""), 1100)
        await send(VADUserStoppedSpeakingFrame(stop_secs=.96), 3960)
        assert not call.turns and dialogue.fragment_timeout
        await send(TranscriptionFrame("non merci", "a", ""), 4050)
        assert dialogue.fragment_timeout is None
        assert call.turns[0]["caller"]["text"] == "Oui non merci"
        assert call.turns[0]["stt_segments"] == 2 and call.turns[0]["ms"]["stt"] == 1050
        call.turns[0]["status"] = "complete"
        await send(VADUserStartedSpeakingFrame(start_secs=.12), 5000)
        await send(TranscriptionFrame("Oui", "a", ""), 6150)
        await send(VADUserStoppedSpeakingFrame(stop_secs=.96), 6500)
        assert call.turns[1]["ms"]["stt"] == 610
        call.turns[1]["status"] = "complete"
        await send(VADUserStartedSpeakingFrame(start_secs=.12), 7000)
        await send(TranscriptionFrame("Oui", "a", ""), 8050)
        await send(VADUserStoppedSpeakingFrame(stop_secs=.96), 9960)
        with patch("bot.asyncio.sleep", AsyncMock()):
            await dialogue.fragment_timeout
        assert call.turns[-1]["caller"]["text"] == "[unclear]"
        await dialogue.shutdown()
    print("Fragment, final timing and missing ending checks passed.")


if __name__ == "__main__":
    asyncio.run(check())

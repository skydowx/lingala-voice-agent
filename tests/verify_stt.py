"""Exercise transcription retries with no network or API key."""
import asyncio
from unittest.mock import AsyncMock, patch

import httpx

from agent.speech import GeminiSTT


async def verify():
    stt = GeminiSTT(None)
    for effects, expected in [
        ([httpx.ReadTimeout("slow"), "Oui"], "Oui"),
        ([TimeoutError(), TimeoutError()], "[unclear]"),
        ([ValueError("missing text")], "[unclear]"),
    ]:
        with patch("agent.speech.transcribe", AsyncMock(side_effect=effects)) as request:
            frames = [f async for f in stt.run_stt(b"fake audio")]
            assert request.await_count == len(effects)
            assert len(frames) == 1 and frames[0].text == expected
    print("Passed transcription recovery checks.")


if __name__ == "__main__":
    asyncio.run(verify())

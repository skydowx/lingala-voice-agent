"""Check that failures don't repeat speech or expose private API responses."""
import asyncio
import io
import wave
import base64
import httpx
from unittest.mock import AsyncMock, Mock, patch

from agent.interview import Interview, CLOSE
from agent.providers import Providers, error_code
from bot import Dialogue


async def verify():
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(bytes(960))
    responses = [503, 200, 429]

    def handle(request):
        status = responses.pop(0)
        assert request.url.path == "/v1beta/interactions"
        return httpx.Response(status, json={"steps": [{"type": "model_output", "content": [
            {"type": "audio", "data": base64.b64encode(data.getvalue()).decode()}]}]})

    with patch.dict("os.environ", GEMINI_API_KEY="test", TTS_PROVIDER="gemini"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            call = Interview()
            provider = Providers(None, http, call)
            assert [b async for b in provider.audio("Mbote")] == [bytes(960)]
            dialogue = Dialogue(call, provider)
            dialogue.push_frame = AsyncMock()
            with patch("bot.cached_audio", side_effect=lambda text: bytes(960) if text == CLOSE else None):
                dialogue.start_response()
                await dialogue.job
            assert call.errors[0]["code"] == "quota_or_rate_limit" and not responses
            assert call.outcome == "error" and call.turns[-1]["emergency_close"]
            assert call.turns[-1]["agent"]["planned_text"] == CLOSE
            assert "transcript" not in call.record()
            await dialogue.shutdown()

    async def interrupted(text):
        yield bytes(960)
        raise httpx.ReadTimeout("private")
    with patch.object(provider, "_audio", side_effect=interrupted) as mock:
        try:
            async for _ in provider.audio("Mbote"):
                pass
        except httpx.ReadTimeout as e:
            assert error_code(e) == "transient"
        else:
            raise AssertionError("Unexpected successful audio")
        assert mock.call_count == 1

    dialogue = Dialogue(Interview(), provider)
    dialogue.start_response = Mock()
    with patch("bot.asyncio.sleep", AsyncMock()):
        await dialogue.on_silence()
    dialogue.start_response.assert_called_once_with("[unclear]")
    print("Gemini audio, retries, quota, local close and silence checks passed.")

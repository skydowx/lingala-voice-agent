"""Check the speech request locally with a fake key and silent PCM."""
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from bot import Dialogue, Providers
from agent.interview import AGE, GREETING, Interview
from agent.prepare_probes import cached_audio


async def verify():
    def respond(request):
        assert request.url.host == "api.elevenlabs.io"
        assert request.url.path.endswith("/text-to-speech/test-voice/stream")
        assert request.url.params["output_format"] == "pcm_24000"
        assert request.headers["xi-api-key"] == "test-only"
        assert json.loads(request.content)["model_id"] == "eleven_v3"
        return httpx.Response(200, content=bytes(960))

    with patch.dict(os.environ, {"TTS_PROVIDER": "elevenlabs", "ELEVENLABS_API_KEY": "test-only", "ELEVENLABS_VOICE_ID": "test-voice"}):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            provider = Providers(None, http, None)
            assert b"".join([chunk async for chunk in provider.audio("Mbote!")]) == bytes(960)
            with TemporaryDirectory() as folder:
                path = Path(folder) / "test.pcm"
                with patch("agent.prepare_probes.probe_path", return_value=path):
                    assert cached_audio(AGE) is None
                    path.write_bytes(b"x")
                    assert cached_audio(AGE) is None
                    path.write_bytes(bytes(960))
                    assert cached_audio("arbitrary answer") is None
                    dialogue = Dialogue(Interview(), provider)
                    turn = {"ms": {}}
                    audio = [chunk async for chunk in dialogue.speech(GREETING, turn)]
                    assert audio == [bytes(960)]
                    assert turn == {"ms": {}, "tts_cached": True}
                    assert not dialogue.prepared
    print("ElevenLabs streaming and cached script checks passed.")


if __name__ == "__main__":
    asyncio.run(verify())

"""Offline by default. --live-topics sends four synthetic text examples to Gemini."""
import argparse
import asyncio
import json
import os
from unittest.mock import Mock, patch

import httpx
from openai._base_client import get_platform

from bot import Dialogue, Providers, gemini_client
from agent.interview import PROBES, Interview


async def verify_routes():
    release = asyncio.Event()

    async def classify(answer, turn):
        await release.wait()
        return "trust"

    providers = Mock(classify=classify)
    dialogue = Dialogue(Interview(source="test"), providers)
    direct = {"id": 1, "phase": "perception"}
    mixed = {"id": 2, "phase": "influences"}
    try:
        assert await dialogue.probe("Libota na ngai", direct) == PROBES["family"]
        assert not dialogue.labels[1].done()
        release.set()
        await dialogue.labels[1]
        assert direct["topic"] == "family" and direct["answer_topic"] == "trust"
        assert await dialogue.probe("Libota mpe mbongo", mixed) == PROBES["trust"]
        assert mixed["route"] == "model"
        dialogue.interim = "Pas le trajet"
        dialogue.preview_label()
        assert dialogue.preview is None
        dialogue.call.adult = True
        dialogue.call.phase = "perception"
        dialogue.preview_label()
        assert dialogue.preview
        final = {"phase": "perception", "ms": {}}
        await dialogue.probe("Pas le trajet.", final)
        assert final["interim_matched"] and final["model_topic"] == "trust"
        dialogue.preview_label()
        changed = {"phase": "perception", "ms": {}}
        await dialogue.probe("Pas le trajet mais le prix", changed)
        assert "interim_matched" not in changed and dialogue.preview is None
    finally:
        await dialogue.shutdown()


async def verify():
    await verify_routes()

    def respond(request):
        assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        assert request.headers["authorization"] == "Bearer fake-gemini"
        body = json.loads(request.content)
        assert body["model"] == "gemini-3.5-flash-lite"
        assert body["reasoning_effort"] == "minimal"
        assert body["stream"] and body["messages"][-1]["content"] == "Le trajet."
        data = ""
        for token in (None, "tra", "vel"):
            event = {"choices": [{"index": 0, "delta": {"content": token}}]}
            data += f"data: {json.dumps(event)}\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=data + "data: [DONE]\n\n")

    call = Mock()
    call.now.side_effect = [100, 120]
    turn = {"phase": "perception", "ms": {}}
    with patch.dict(os.environ, {"TTS_PROVIDER": "elevenlabs", "GEMINI_API_KEY": "fake-gemini",
                                 "ELEVENLABS_API_KEY": "fake-eleven",
                                 "GEMINI_MODEL": "gemini-3.5-flash-lite"}):
        async with gemini_client() as client:
            # Avoid the SDK platform lookup worker in restricted offline environments.
            client._platform = get_platform()
            with patch.object(client, "_client", httpx.AsyncClient(transport=httpx.MockTransport(respond))):
                async with client._client:
                    result = await Providers(client, None, call).classify("Le trajet.", turn)
    assert result == "travel" and turn["ms"]["llm"] == 20
    print("Passed Gemini routing, streaming and timing checks.")


async def verify_live_topics():
    cases = [
        ("Naïebite. Si je peux faire confiance aux informations sur les vaccins.", "trust"),
        ("Nayokaki nsango ya mangwele na radio, na émission ya tongo.", "information"),
        ("Nakoki kotya motema na nsango wana te, je doute de sa crédibilité.", "trust"),
        ("Nazwaki nsango na radio, pas chez le médecin.", "information"),
    ]
    async with httpx.AsyncClient() as http, gemini_client(http) as client:
        provider = Providers(client, http, Interview())
        for answer, expected in cases:
            turn = {"ms": {}}
            result = await provider.classify(answer, turn)
            print(expected, result, turn["ms"])
            assert result == expected, answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-topics", action="store_true", help="Use live Gemini credits")
    if parser.parse_args().live_topics:
        asyncio.run(verify_live_topics())
    else:
        asyncio.run(asyncio.wait_for(verify(), timeout=10))

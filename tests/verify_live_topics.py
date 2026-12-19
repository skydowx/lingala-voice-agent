"""Offline checks for persistent classification and cancellation isolation."""
import asyncio
import json
from unittest.mock import AsyncMock, patch

from agent.interview import Interview
from agent.live_topics import LiveTopics


async def verify():
    from agent.interview import PROBES
    assert not any(a != b and b.startswith(a) for a in PROBES for b in PROBES)
    events = asyncio.Queue()
    events.put_nowait('{"setupComplete":{}}')
    socket = AsyncMock()
    socket.recv.side_effect = events.get
    live = LiveTopics(Interview(), "Test")
    with patch.dict("os.environ", GEMINI_API_KEY="test"), patch("agent.live_topics.connect", AsyncMock(return_value=socket)) as connect:
        await live.open()
        old = asyncio.create_task(live.classify("Pas le trajet", {"ms": {}}))
        while socket.send.await_count < 2:
            await asyncio.sleep(0)
        old.cancel()
        await asyncio.gather(old, return_exceptions=True)
        turn = {"ms": {}}
        new = asyncio.create_task(live.classify("Le prix", turn))
        for word in ("Travel.", "Cost."):
            events.put_nowait(json.dumps({"serverContent": {"outputTranscription": {"text": word}}}))
            events.put_nowait('{"serverContent":{"turnComplete":true}}')
        assert await new == "cost"
        assert turn["live_connection"] == 1 and "llm" in turn["ms"]
        assert connect.await_count == 1
        assert socket.send.await_count == 3
        # The caller should not wait for Gemini's unused audio to finish.
        events.put_nowait('{"serverContent":{"outputTranscription":{"text":"Fa"}}}')
        events.put_nowait('{"serverContent":{"outputTranscription":{"text":"mily"}}}')
        early = {"ms": {}}
        assert await live.classify("Ma famille", early) == "family"
        assert early["live_early_label"]
        events.put_nowait('{"serverContent":{"turnComplete":true}}')
        events.put_nowait('{"serverContent":{"interrupted":true}}')
        try:
            await live.classify("Autre", {"ms": {}})
        except RuntimeError:
            assert live.socket is None
        else:
            raise AssertionError("Interrupted response accepted")
        await live.close()
        socket.close.assert_awaited_once()
    print("Live socket reuse, cancellation and interrupted response checks passed.")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(verify(), 5))

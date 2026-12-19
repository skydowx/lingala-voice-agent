"""Run every offline check in one process, without writing a call record."""
import asyncio
import unittest

from tests import (replay, verify_endpoint, verify_gemini, verify_live_topics,
                   verify_overlap, verify_recovery, verify_speech, verify_streaming, verify_stt)


async def main():
    verify_streaming.verify()
    await verify_speech.verify()
    await verify_recovery.verify()
    await verify_stt.verify()
    await verify_gemini.verify()
    await verify_live_topics.verify()
    await verify_endpoint.check()
    await verify_overlap.verify()
    await replay.replay()
    print("Pipecat replay passed.")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover("tests")
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    asyncio.run(asyncio.wait_for(main(), 30))

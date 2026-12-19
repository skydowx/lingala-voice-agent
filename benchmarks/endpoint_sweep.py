"""Stream synthetic PCM at real speed. No model or speech output in this diagnostic."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
from websockets.asyncio.client import connect

from bot import recognition
from benchmarks.score_probes import CASES


def fixtures():
    clips = {topic: Path("calls", hashlib.sha256(text.encode()).hexdigest()+".pcm").read_bytes()
             for pair in CASES.values() for text, topic in pair}
    # Extend existing quiet clause boundaries in the cached 24 kHz recordings.
    for topic, at, existing, total in (("travel", 1000, 200, 450), ("cost", 1900, 110, 650)):
        audio = clips[topic]
        clips[f"{topic}-{total}"] = audio[:48*at] + bytes(48*(total-existing)) + audio[48*at:]
    for gap in (550, 850):
        clips[f"correction-{gap}"] = (Path("calls/2.pcm").read_bytes() +
                                    bytes(48*gap) + Path("calls/3.pcm").read_bytes())
    return clips


async def run(ms):
    stt = recognition(None)
    settings = stt._prepare_settings()
    settings.update(endpointing=ms/1000, sample_rate=16000)
    response = await stt._setup_gladia(settings)
    async with connect(response["url"],close_timeout=1) as ws:
        stt._websocket = ws
        clock = asyncio.get_running_loop().time
        start = clock()
        results = {"endpoint_ms":ms,"clips":[],"finals":[]}

        async def listen():
            async for raw in ws:
                event = json.loads(raw)
                if event["type"] == "transcript" and event["data"]["is_final"]:
                    u = event["data"]["utterance"]
                    row = dict(start=round(u["start"]*1000), end=round(u["end"]*1000),
                               received=round((clock()-start)*1000), text=u["text"])
                    results["finals"].append(row)
                    print(ms, row, flush=True)
        job = asyncio.create_task(listen())
        try:
            offset = 0
            for name, pcm in fixtures().items():
                audio = resample_poly(np.frombuffer(pcm,"<i2").astype(float),2,3).clip(-32768,32767).astype("<i2").tobytes()
                results["clips"].append(dict(name=name, start=offset, end=offset+len(audio)//32))
                audio += bytes(32*2200)
                for i in range(0,len(audio),640):
                    chunk = audio[i:i+640]
                    offset += len(chunk)//32
                    await asyncio.sleep(max(0, start+offset/1000-clock()))
                    await stt._send_audio(chunk)
            await ws.send(json.dumps({"type":"stop_recording"}))
            await asyncio.sleep(1)
            if job.done():
                await job
        finally:
            job.cancel()
            await asyncio.gather(job,return_exceptions=True)
            Path(f"calls/sweep-{ms}.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))


async def main():
    os.environ["STT_PROVIDER"]="gladia"
    for ms in map(int, sys.argv[1:]):
        try:
            await run(ms)
        except Exception as exc:
            print(ms, type(exc).__name__, "setup" if "initialize" in str(exc) else "stream")


if __name__ == "__main__":
    asyncio.run(main())

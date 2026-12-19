"""Optional one-time synthesis of the public probe library for low-latency calls."""
import argparse
import asyncio
import hashlib
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from elevenlabs import AsyncElevenLabs

from agent.voice import MODEL, VOICE, synthesize
from agent.interview import AGE, CLOSE, GREETING, PROBES, Q1, Q2

SCRIPT = {"greeting": GREETING, "age": AGE, "question1": Q1, "question2": Q2, "close": CLOSE}


def cached_audio(text):
    if text not in SCRIPT.values() and text not in PROBES.values():
        return None
    try:
        pcm = probe_path(text).read_bytes()
    except OSError:
        return None
    return pcm if pcm and len(pcm) % 2 == 0 else None


def use_gemini():
    return os.getenv("TTS_PROVIDER", "gemini") == "gemini"


def voice_id():
    return os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")


def probe_path(text):
    signature = f"eleven_v3|pcm_24000|{voice_id()}|{text}"
    if use_gemini():
        signature = f"{MODEL}|pcm_24000|{VOICE}|{text}"
    return Path("calls/probes") / (hashlib.sha256(signature.encode()).hexdigest() + ".pcm")


async def prepare(include_script=False, demo=False):
    load_dotenv()
    async with httpx.AsyncClient(timeout=40) as http:
        client = None if use_gemini() else AsyncElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"], httpx_client=http)
        prompts = PROBES | SCRIPT if include_script else PROBES
        if demo:
            prompts = {key: PROBES[key] for key in ("concern", "travel", "family")}
        for topic, text in prompts.items():
            path = probe_path(text)
            if cached_audio(text):
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            if use_gemini():
                pcm = await synthesize(http, text)
            else:
                chunks = client.text_to_speech.stream(
                    voice_id=voice_id(), model_id="eleven_v3", output_format="pcm_24000",
                    text=text, request_options={"max_retries": 0})
                pcm = b"".join([chunk async for chunk in chunks])
            if not pcm or len(pcm) % 2:
                raise ValueError("Incomplete PCM")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(pcm)
            tmp.replace(path)
            print("Prepared", topic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--demo", action="store_true", help="Prepare only the three sample follow-ups")
    options.add_argument("--include-script", action="store_true", help="Also prepare five fixed interview lines")
    args = parser.parse_args()
    asyncio.run(prepare(args.include_script, args.demo))

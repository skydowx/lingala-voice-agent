"""Paid, synthetic-only Live WebRTC pause checks followed by four benchmark blocks."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

from benchmarks.benchmark import BenchDialogue, block, paired_trials
from benchmarks.endpoint_sweep import fixtures
from benchmarks.score_endpoint import audit, check_pause
from benchmarks.score_benchmark import quality, stats, v2v


async def main(root, ms, resume=False):
    root.mkdir(parents=True, exist_ok=resume)
    settings = dict(GEMINI_LIVE_TOPICS="1", GLADIA_ENDPOINT_MS=str(ms), STT_PROVIDER="gladia")
    with patch.dict(os.environ, **settings), patch("bot.Dialogue", BenchDialogue):
        clips = fixtures()
        cases = [("travel-450","travel"), ("cost-650","cost"),
                 ("correction-550","travel"), ("correction-850","travel")]
        trials = [(i,0,0,target,clips[key]) for i,(key,target) in enumerate(cases)]
        settings_path = root / "settings.json"
        timing = ({"local_silence_ms": 416, "hold_ms": [800, 920, 1180, 1300], "anticipation": True}
                  if os.getenv("OVERLAP_TURNS", "1") == "1" else {"local_silence_ms": 960})
        config = {"endpoint_ms": ms, **timing}
        if settings_path.exists():
            if json.loads(settings_path.read_text()) != config:
                raise ValueError("Timing settings changed. Use a new output directory.")
        else:
            settings_path.write_text(json.dumps(config))
        if not (root / "block-pause.json").exists():
            await block("pause", root, trials)
        pauses = json.loads((root / "block-pause.json").read_text())
        check_pause(pauses)
        print("Pause follow-ups correct:", sum(map(quality, pauses)), "/", len(pauses))
        print("PAUSE TIMING AND TRANSCRIPT PASS", flush=True)
        for i in range(4):
            trials = [(pos,0,0,topic,pcm) for pos,slot,_,topic,pcm in paired_trials(i) if slot == 0]
            path = root / f"block-{i}.json"
            if resume and path.exists():
                if len(json.loads(path.read_text())) != len(trials):
                    raise RuntimeError("Partial block retained, use a new output directory")
                continue
            for attempt in range(4):
                try:
                    await block(i, root, trials)
                    break
                except RuntimeError as exc:
                    if str(exc) != "transcription_unavailable" or path.exists() or attempt == 3:
                        raise
                    await asyncio.sleep(12 * (attempt + 1))
        rows = audit(root, allow_new_clips=True)
        print("Median (ms)", stats(rows)["median_ms"], "correct under 1s",
              sum(quality(row) and v2v(row) < 1000 for row in rows))
        if not all(map(quality, pauses + rows)):
            raise SystemExit("Follow-up quality check failed. All measurements retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ms", type=int, choices=(100,200,350), default=200)
    parser.add_argument("--output", type=Path, default=Path("calls/endpoint"))
    parser.add_argument("--resume", action="store_true", help="Reuse complete blocks after an interrupted run")
    args = parser.parse_args()
    asyncio.run(main(args.output, args.ms, args.resume))

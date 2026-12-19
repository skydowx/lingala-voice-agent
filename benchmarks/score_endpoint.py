"""Audit Live-only WebRTC measurements against the stored paired benchmark."""
import json
from pathlib import Path
import sys

from benchmarks.score_benchmark import LIVE, read_blocks, stats, v2v, quality


def check_pause(rows):
    assert len(rows) == 4
    for position, row in enumerate(rows):
        assert row["position"] == position
        assert row["expected"] == ("cost" if position == 1 else "travel")
        t = row["turn"]
        assert t["status"] == "complete" and t["route"] == "model", row["position"]
        assert t["agent"]["at_ms"] >= row["queued_ms"] + row["clip_ms"]
        assert t["speech_end_ms"] >= row["queued_ms"] + row["clip_ms"] - 450
        text = t["caller"]["text"].lower()
        if row["position"] >= 2:
            assert "mitungisi" in text and "trajet" in text, text
        else:
            assert "prix" in text and "trajet" in text, text


def audit(root, *, allow_new_clips=False):
    pauses = json.loads((root / "block-pause.json").read_text())
    check_pause(pauses)
    before = [r for r in read_blocks(Path("benchmarks/results/paired")) if r["model"] == LIVE]
    after = []
    for i in range(4):
        rows = json.loads((root / f"block-{i}.json").read_text())
        assert len(rows) == 4
        after.extend(rows)
    paired = True
    for old, new in zip(before, after, strict=True):
        for key in ("block", "position", "expected", "model"):
            assert old[key] == new[key], key
        if old["audio_sha256"] != new["audio_sha256"]:
            if not allow_new_clips:
                raise ValueError("Caller clips differ from the saved baseline")
            paired = False
    for r in pauses + after:
        t = r["turn"]
        assert t["llm_model"] == LIVE and t["live_connection"] >= 1
        assert t["tts_cached"] and t["status"] == "complete"
        assert v2v(r) == t["agent"]["at_ms"] - t["speech_end_ms"]
    print("Pause tests", stats(pauses))
    if not paired:
        print("New caller audio. Skipping comparison to archived clips.")
    for name, rows in ([("Before", before), ("After", after)] if paired else [("Current", after)]):
        print(name, stats(rows))
        for key in ("travel", "cost", "trust", "family"):
            group = [r for r in rows if r["expected"] == key]
            print(key, list(map(v2v, group)), sum(map(quality, group)), "correct")
    if paired:
        print("Faster repeats", sum(v2v(b)<v2v(a) for a,b in zip(before,after)))
    return after


if __name__ == "__main__":
    audit(Path(sys.argv[1] if len(sys.argv)>1 else "calls/endpoint"))

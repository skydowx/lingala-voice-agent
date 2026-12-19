"""Check block balance, paired audio, provider routing, quality and voice latency offline."""
import json
from pathlib import Path
from statistics import median
import sys

from agent.interview import PROBES, summary, normalize
from benchmarks.score_probes import CASES

LIVE, FLASH = MODELS = ("gemini-4-live", "gemini-3.5-flash-lite")
TOPICS = [topic for pair in CASES.values() for _, topic in pair]


def quality(row):
    turn, target = row["turn"], row["expected"]
    return (turn.get("route") == "model" and not turn.get("fallback")
            and turn.get("llm_model") == row["model"] and "llm" in turn["ms"]
            and turn.get("model_topic") == target and turn.get("topic") == target
            and turn["agent"]["planned_text"] == PROBES[target])


def v2v(row):
    return row["turn"]["ms"]["voice_to_voice"]


def read_blocks(path, n=4):
    rows, hashes = [], {}
    for index in range(n):
        block = json.loads((path / f"block-{index}.json").read_text())
        assert len(block) == 8
        for i, row in enumerate(block):
            pos, slot = divmod(i, 2)
            assert (row["block"], row["position"], row["slot"]) == (index, pos, slot)
            expected = TOPICS[(pos + index) % 4]
            assert expected == row["expected"]
            assert hashes.setdefault(expected, row["audio_sha256"]) == row["audio_sha256"]
            assert row["model"] == MODELS[(pos + slot) % 2]
            t = row["turn"]
            assert t["status"] == "complete" and t["tts_cached"]
            assert t.get("llm_model", row["model"]) == row["model"]
            assert v2v(row) == t["agent"]["at_ms"] - t["speech_end_ms"]
        rows.extend(block)
    assert len(set(hashes.values())) == 4
    return rows


def stats(rows):
    return dict(n=len(rows), correct=sum(map(quality, rows)),
                fast=sum(v2v(r) < 2000 for r in rows),
                fast_correct=sum(quality(r) and v2v(r) < 2000 for r in rows),
                median_ms=median(map(v2v, rows)),
                stages=summary([r["turn"] for r in rows]))


def report(rows):
    pairs = [dict((r["model"], r) for r in rows[i:i+2]) for i in range(0, len(rows), 2)]
    for model in MODELS:
        group = [p[model] for p in pairs]
        print(model, stats(group))
        for topic in TOPICS:
            subset = [r for r in group if r["expected"] == topic]
            print(topic, list(map(v2v, subset)), "correct", sum(map(quality, subset)))
        for r in group:
            if not quality(r):
                print("Miss", r["block"], r["expected"], r["turn"].get("model_topic"), r["turn"]["caller"]["text"])
    identical = [p for p in pairs if normalize(p[LIVE]["turn"]["caller"]["text"]) ==
                                    normalize(p[FLASH]["turn"]["caller"]["text"])]
    for label, group in [("all", pairs), ("same normalized transcript", identical),
                         ("both correct", [p for p in pairs if all(map(quality, p.values()))])]:
        deltas = [v2v(p[FLASH]) - v2v(p[LIVE]) for p in group]
        if deltas:
            print(label, len(group), "Live faster", sum(d > 0 for d in deltas), "median savings", median(deltas))


if __name__ == "__main__":
    report(read_blocks(Path(sys.argv[1] if len(sys.argv) > 1 else "calls/paired")))

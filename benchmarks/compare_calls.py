"""Compare two runs of the seven-clip WebRTC scenario, offline."""
import argparse
import json
from pathlib import Path
from statistics import median

from agent.interview import summary


def read(path):
    record = json.loads(path.read_text())
    turns = record["transcript"]
    assert record["consent"] and record["adult"] and record["outcome"] == "completed"
    assert len(turns) == 8 and turns[3]["status"] == "interrupted"
    assert 0 <= turns[3]["interrupt_to_quiet_ms"] < 1000
    assert turns[4]["corrects"] == turns[3]["id"]
    assert record["answers"]["perception"]["turn_id"] == turns[4]["id"]
    assert [t["topic"] for t in turns[3:7]] == ["concern", "travel", "travel", "family"]
    assert summary(turns) == record["latency_ms"]
    assert record["latency_ms"]["llm"]["n"] >= 3
    return record


def compare(before, after):
    def prompts(record):
        return [t["agent"]["planned_text"] for t in record["transcript"]]

    assert prompts(before) == prompts(after), "Review changed interview wording"
    print("All eight prompts match. Correction and interruption checks passed.")
    print("Stage               P50 before/after    P95 before/after (ms)")
    for stage, old in before["latency_ms"].items():
        new = after["latency_ms"][stage]
        if not old["n"] or not new["n"]:
            print(f'{stage:18} unavailable for comparison (n={old["n"]} / {new["n"]})')
            continue
        if old["n"] != new["n"]:
            print(f'{stage:18} sample counts differ (n={old["n"]} / {new["n"]})')
        print(f'{stage:18} {old["p50"]:6} / {new["p50"]:5}      {old["p95"]:6} / {new["p95"]:5}')
    for record in (before, after):
        values = [t["ms"]["voice_to_voice"] for t in record["transcript"]
                  if t["status"] == "complete" and "voice_to_voice" in t["ms"]]
        assert len(values) == 6
        print(f"Median averaging middle pair = {median(values)} ms. Under 2 s = {sum(v < 2000 for v in values)}/6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    compare(read(args.before), read(args.after))

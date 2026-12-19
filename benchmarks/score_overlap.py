"""Compare the same synthetic WebRTC clips across timing strategies. Offline."""
import json
from pathlib import Path
from statistics import median
import sys

from benchmarks.compare_calls import read as read_interview
from agent.interview import AGE, CLOSE, GREETING, PROBES, Q1, Q2
from benchmarks.score_endpoint import check_pause
from benchmarks.score_benchmark import LIVE, quality, stats, v2v


def load(root):
    def read(index):
        return json.loads((root / f"block-{index}.json").read_text())
    pauses = read("pause")
    check_pause(pauses)
    trials = [row for i in range(4) for row in read(i)]
    assert len(trials) == 16
    for row in trials + pauses:
        turn = row["turn"]
        assert turn["llm_model"] == LIVE and turn["route"] == "model"
        assert turn["tts_cached"] and turn["status"] == "complete"
        assert v2v(row) == turn["agent"]["at_ms"] - turn["speech_end_ms"]
        if "stt_final_ms" in turn:
            assert turn["stt_final_ms"] - turn["speech_end_ms"] == turn["ms"]["stt"]
        if "queued_ms" in row:
            assert turn["agent"]["at_ms"] >= row["queued_ms"] + row["clip_ms"]
    return trials, pauses


def describe(rows):
    values = stats(rows)
    print(f'{values["correct"]}/{len(rows)} correct, '
          f'{sum(quality(r) and v2v(r)<1000 for r in rows)} correct under 1s, '
          f'{values["fast_correct"]} correct under 2s, '
          f'{sum(r["turn"].get("anticipated",False) for r in rows)} anticipated')
    print("Median (ms)", values["median_ms"], "stages", values["stages"])


def compare(path, baseline_path=Path("benchmarks/results/endpoints")):
    baseline, old_pause = load(baseline_path)
    rows, pauses = load(path)
    for a,b in zip(baseline + old_pause, rows + pauses, strict=True):
        for key in ("block", "position", "expected", "audio_sha256"):
            assert a[key] == b[key], key
    print("Previous settings")
    describe(baseline)
    print(path)
    describe(rows)
    savings = [v2v(a)-v2v(b) for a,b in zip(baseline, rows)]
    print("Faster", sum(delta > 0 for delta in savings), "paired median saving (ms)", median(savings))
    for topic in ("travel","cost","trust","family"):
        print(topic, [v2v(r) for r in rows if r["expected"] == topic])
    print("Pause and correction tests")
    describe(pauses)
    print([v2v(r) for r in pauses])
    if not all(map(quality,rows + pauses)):
        raise SystemExit("Review missed probes.")


def check_interview(path):
    record = read_interview(path)
    turns = record["transcript"]
    assert [t["agent"]["planned_text"] for t in turns] == [
        GREETING, AGE, Q1, PROBES["concern"], PROBES["travel"], Q2, PROBES["family"], CLOSE]
    values = []
    for t in turns:
        if t.get("tts_cached"):
            assert "tts" not in t["ms"]
        if t["status"] == "complete" and "caller" in t:
            assert t["ms"]["voice_to_voice"] == t["agent"]["at_ms"] - t["speech_end_ms"]
            values.append(t["ms"]["voice_to_voice"])
    assert len(values) == 6
    print(path, "median (ms)", median(values), "under 1s", sum(v < 1000 for v in values),
          "interruption to quiet (ms)", turns[3]["interrupt_to_quiet_ms"])
    print(record["latency_ms"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=Path("benchmarks/results/overlap"))
    parser.add_argument("--baseline", type=Path, default=Path("benchmarks/results/endpoints"))
    args = parser.parse_args()
    compare(args.run, args.baseline)
    if len(sys.argv) == 1:
        check_interview(Path("sample/interview.json"))
        for path in sorted(Path("benchmarks/results").glob("overlap-interview*.json")):
            check_interview(path)

"""Score only the two intended Gemini decisions in each mixed-language call."""
import json
import statistics
import sys
from pathlib import Path

from agent.interview import PROBES, summary

# Expected topics are used only to score the finished call.
CASES = {
    "contrast": [
        ("Ce n'est pas le prix, c'est le trajet qui est difficile mpo na ngai.", "travel"),
        ("Le trajet ezali facile mais le prix est trop élevé pour moi.", "cost"),
    ],
    "sources": [
        ("Nayebi te si je peux faire confiance aux informations sur les vaccins.", "trust"),
        ("Ce ne sont pas les voisins, c'est surtout ma famille qui influence ngai.", "family"),
    ],
}


def evaluate(record, case):
    if record["outcome"] != "completed" or not record["consent"] or not record["adult"]:
        raise ValueError("Incomplete interview")
    turns = [t for t in record["transcript"] if t["phase"] in ("perception", "influences")
             and not t.get("stt_unclear")]
    results = []
    for turn, (_, expected) in zip(turns, CASES[case], strict=True):
        if turn["status"] != "complete" or "voice_to_voice" not in turn["ms"]:
            raise ValueError("Missing completed reply measurement")
        correct = (turn.get("route") == "model" and not turn.get("fallback")
                   and "llm" in turn["ms"] and turn.get("model_topic") == expected
                   and turn["agent"]["planned_text"] == PROBES[expected])
        print(case, expected, "PASS" if correct else "FAIL", turn.get("model_topic"), turn["ms"])
        results.append((turn, correct))
    return results


if __name__ == "__main__":
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "calls")
    rows = []
    for name in CASES:
        rows.extend(evaluate(json.loads((directory / f"{name}.json").read_text()), name))
    values = [turn["ms"]["voice_to_voice"] for turn, _ in rows]
    print(summary([turn for turn, _ in rows]))
    print("Median (ms)", statistics.median(values))
    print("Correct and under 2 seconds", sum(ok and ms < 2000 for (_, ok), ms in zip(rows, values)), "/", len(rows))
    if not all(ok for _, ok in rows):
        raise SystemExit("Review failed selections before claiming a latency improvement.")

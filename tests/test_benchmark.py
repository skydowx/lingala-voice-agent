import unittest

from agent.interview import PROBES
from benchmarks.score_benchmark import LIVE, quality, stats


def result(ms):
    return {"model": LIVE, "expected": "trust", "turn": {
        "status": "complete", "route": "model", "llm_model": LIVE,
        "model_topic": "trust", "topic": "trust", "ms": {"llm": 700, "voice_to_voice": ms},
        "agent": {"planned_text": PROBES["trust"]}}}


class Scores(unittest.TestCase):
    def test_strict_cutoff(self):
        scores = stats([result(1999), result(2000)])
        self.assertEqual(scores["fast_correct"], 1)
        self.assertEqual(scores["median_ms"], 1999.5)
        self.assertEqual(scores["stages"]["voice_to_voice"]["p50"], 1999)

    def test_no_quality_credit_for_fallback_or_wrong_question(self):
        for edit in ({"fallback": True}, {"model_topic": "information"},
                     {"agent": {"planned_text": PROBES["information"]}},
                     {"route": "explicit_cue"}, {"llm_model": "different"}):
            row = result(1200)
            row["turn"].update(edit)
            self.assertFalse(quality(row))
            self.assertEqual(stats([row])["fast_correct"], 0)

    def test_missing_llm_keeps_reply_in_distribution(self):
        row = result(6200)
        del row["turn"]["ms"]["llm"]
        scores = stats([result(1400), row])
        self.assertEqual(scores["correct"], 1)
        self.assertEqual(scores["stages"]["llm"]["n"], 1)
        self.assertEqual(scores["stages"]["voice_to_voice"]["p95"], 6200)

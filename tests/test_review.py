import unittest
from unittest.mock import AsyncMock

from agent.interview import Interview


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_scope(self):
        from agent.review import AudioReview
        call = Interview()
        review = AudioReview(None, call, AsyncMock(return_value="Second version"))
        review.start()
        review.feed(b"screening")
        self.assertFalse(review.take())
        call.adult = call.consent = True
        call.phase = "perception"
        review.feed(bytes(20000))
        review.start()
        review.feed(bytes(32000))
        data = review.take()
        self.assertEqual(len(data), 9600 + 32000)
        turn = call.begin("First version")
        await review.check(turn, data)
        self.assertTrue(turn["second_pass"]["disagrees"])
        self.assertEqual(turn["caller"]["text"], "First version")
        call.finish("withdrawn")
        review.submit(turn, data)
        self.assertFalse(review.jobs)
        self.assertNotIn("transcript", call.record())

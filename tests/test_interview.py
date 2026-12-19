import unittest
from unittest.mock import AsyncMock

from agent.interview import Interview, AGE, CLOSE, GREETING, Q1, summary, valid_question, PROBES, Q2, select_probe, immediate_probe


class Rules(unittest.IsolatedAsyncioTestCase):
    def test_immediate_questions(self):
        self.assertEqual(immediate_probe("Nazali na mitungisi", {"phase": "perception"}), PROBES["concern"])
        self.assertEqual(immediate_probe("Non, je voulais dire le trajet.", {"phase": "probe", "corrects": 4}), PROBES["travel"])
        self.assertEqual(immediate_probe("Makanisi ya libota", {"phase": "influences"}), PROBES["family"])
        self.assertEqual(immediate_probe("Bisi mibale", {"phase": "probe"}), Q2)

    def test_nuance_waits_for_model(self):
        for text in ("Libota mpe mbongo", "Nazali na mitungisi te", "Pas le trajet",
                     "Je fais confiance au médecin", "Ma famille " + "mot " * 12):
            turn = {"phase": "perception"}
            self.assertIsNone(immediate_probe(text, turn), text)
            self.assertNotIn("topic", turn)

    def test_single_spoken_question(self):
        self.assertTrue(valid_question("Mpo na nini?"))
        for text in ("?", "Merci. Mpo na nini?", "Nini? Wapi?", "Nini " * 16 + "?"):
            self.assertFalse(valid_question(text))

    def test_dismissed_topic_never_used_as_fallback(self):
        for label in (None, "other", "invalid"):
            self.assertEqual(select_probe("Ce n'est pas le trajet", {"phase": "perception"}, label), PROBES["other"])
        self.assertEqual(select_probe("Pas le trajet, le tarif", {"phase": "perception"}, "cost"), PROBES["cost"])

    def test_family_probe_without_model(self):
        turn = {"phase": "influences"}
        self.assertEqual(select_probe("Makanisi ya libota na ngai.", turn), PROBES["family"])
        self.assertEqual(turn["topic"], "family")

    def test_travel_is_not_a_price(self):
        turn = {"phase": "probe"}
        self.assertEqual(select_probe("Nasengeli kozwa bisi mibale.", turn, "cost"), Q2)
        self.assertEqual(turn["topic"], "travel")

    def test_explicit_fare(self):
        turn = {"phase": "perception"}
        self.assertEqual(select_probe("Le bus est cher.", turn, "cost"), PROBES["cost"])

    def test_prompt_library(self):
        for prompt in [Q1, Q2, *PROBES.values()]:
            self.assertTrue(valid_question(prompt), prompt)

    async def test_unclear_audio_does_not_advance(self):
        for text in ("Oui", "J'ai 24 ans", "[unclear]"):
            await self.say(text)
        self.assertEqual(self.call.phase, "perception")
        self.assertEqual(self.call.answers, {})
        self.assertTrue(self.call.turns[-1]["stt_unclear"])
        self.assertNotIn("stt", self.call.turns[-1]["ms"])
        self.generate.assert_not_called()

    def setUp(self):
        self.call = Interview()
        self.generate = AsyncMock(return_value="Mpo na nini?")

    async def say(self, text):
        t = self.call.begin(text, speech_end=0)
        result = await self.call.respond(t, self.generate)
        t["status"] = "complete"
        return result

    async def test_decline(self):
        self.assertEqual(await self.say("Non merci."), CLOSE)
        self.assertEqual(self.call.outcome, "declined")
        self.assertNotIn("transcript", self.call.record())
        self.generate.assert_not_called()

    async def test_ambiguous(self):
        await self.say("Oui, mais non.")
        self.assertEqual(self.call.phase, "consent")
        self.assertEqual(await self.say("Peut-être"), CLOSE)
        self.assertEqual(self.call.outcome, "unconfirmed")

    async def test_underage(self):
        self.assertEqual(await self.say("Nandimi"), AGE)
        self.assertEqual(await self.say("J’ai 17 ans."), CLOSE)
        self.assertFalse(self.call.adult)
        self.assertNotIn("transcript", self.call.record())
        self.generate.assert_not_called()

    async def test_ambiguous_age(self):
        await self.say("Oui")
        await self.say("Je ne sais pas")
        await self.say("1000")
        self.assertIsNone(self.call.adult)
        self.assertEqual(self.call.outcome, "unconfirmed")

    async def test_cut_off_disclosure(self):
        self.call.begin()["status"] = "interrupted"
        self.assertEqual(await self.say("Oui"), GREETING)
        self.assertIsNone(self.call.consent)

    async def test_withdrawal(self):
        await self.say("Ɛɛ")
        self.assertEqual(await self.say("Mbula 18"), Q1)
        await self.say("Nabangaka.")
        self.assertEqual(await self.say("Pardon, je veux arrêter."), CLOSE)
        self.assertNotIn("transcript", self.call.record())
        self.assertNotIn("answers", self.call.record())

    async def test_correction(self):
        for text in ["Oui", "Oui", "Nabangaka"]:
            await self.say(text)
        self.call.turns[-1]["status"] = "interrupted"
        await self.say("Non, le trajet.")
        self.assertEqual(self.call.answers["perception"]["turn_id"], 4)
        self.assertEqual(self.call.phase, "probe")
        self.assertEqual(self.generate.await_args.args[0], "Non, le trajet.")

    def test_nearest_rank(self):
        turns = [dict(ms={"tts": n}, status="complete") for n in range(20, 0, -1)]
        turns.extend([dict(ms={"tts": 9999}, status="interrupted"), dict(ms={}, status="complete")])
        self.assertEqual(summary(turns)["tts"], dict(n=20, p50=10, p95=19))
        self.assertIsNone(summary(turns)["llm"]["p95"])

    async def test_interrupted_disclosure_then_unclear(self):
        self.call.begin()["status"] = "interrupted"
        self.assertEqual(await self.say("Pardon ?"), GREETING)
        self.assertIsNone(self.call.consent)
        self.assertEqual(await self.say("Nandimi"), AGE)

    async def test_repeat_consent_is_not_age_confirmation(self):
        await self.say("Nandimi")
        await self.say("Oui, je consens.")
        self.assertEqual(self.call.phase, "age")
        self.assertIsNone(self.call.adult)
        self.assertEqual(await self.say("Oui, j’ai 17 ans"), CLOSE)
        self.assertEqual(self.call.outcome, "ineligible")

    async def test_decline_even_when_greeting_interrupted(self):
        self.call.begin()["status"] = "interrupted"
        self.assertEqual(await self.say("Non merci"), CLOSE)
        self.assertEqual(self.call.outcome, "declined")

    async def test_repeated_topic_gets_a_new_question(self):
        for text in ("Oui", "Oui"):
            await self.say(text)
        self.generate.side_effect = lambda text, turn: immediate_probe(text, turn)
        first = await self.say("Ma famille")
        self.call.turns[-1]["agent"] = {"planned_text": first}
        await self.say("Ils en parlent")
        second = await self.say("Ma famille")
        self.assertNotEqual(first, second)
        self.assertIn("libota", second.lower())
        self.assertTrue(valid_question(second))

    async def test_repeated_missing_speech_closes(self):
        for text in ("Oui", "Oui", "[unclear]"):
            await self.say(text)
        self.assertEqual(await self.say("[unclear]"), CLOSE)
        self.assertEqual(self.call.outcome, "unconfirmed")
        self.assertFalse(self.call.answers)

    def test_generated_probe_must_be_grounded(self):
        from agent.interview import grounded_question
        answer = "Je veux prendre mon temps."
        self.assertTrue(grounded_question("Ntango olobi «mon temps», olingi koloba nini?", answer))
        for phrase in ("le prix", "mon", "mon temps. Stop", "Mon temps", "temps et"):
            self.assertFalse(grounded_question(f"Ntango olobi «{phrase}», olingi koloba nini?", answer))
        self.assertFalse(grounded_question("Tu devrais le faire ?", answer))

    async def test_resumed_before_playback_is_same_answer(self):
        for s in ("Oui", "Oui", "Ma famille"):
            await self.say(s)
        self.call.turns[-1]["status"] = "interrupted"
        await self.say("en parle souvent")
        turn = self.call.turns[-1]
        self.assertEqual(turn["continues"], 3)
        self.assertEqual(turn["caller"]["text"], "en parle souvent")
        self.assertEqual(self.call.answers["perception"]["text"], "Ma famille en parle souvent")
        self.assertEqual(self.call.phase, "probe")

    async def test_normal_barge_in_can_answer_audible_question(self):
        for s in ("Oui", "Oui", "Ma famille"):
            await self.say(s)
        self.call.turns[-1].update(status="interrupted", agent={"at_ms": 500})
        await self.say("Ils en parlent souvent.")
        self.assertEqual(self.call.answers["probe"]["text"], "Ils en parlent souvent.")
        self.assertEqual(self.call.phase, "influences")

    async def test_spoken_correction_keeps_both_clauses(self):
        for text in ("Oui", "Oui", "Na libota na ngai, on parle des vaccins"):
            await self.say(text)
        self.call.turns[-1].update(status="interrupted", agent={"at_ms": 500})
        self.generate.side_effect = immediate_probe
        correction = "Pardon, je voulais dire le trajet. Le centre ya santé ezali mosika."
        self.assertEqual(await self.say(correction), PROBES["travel"])
        self.assertEqual(self.call.answers["perception"]["text"], correction)
        self.assertEqual(self.call.turns[-1]["corrects"], 3)
        self.assertEqual(self.call.phase, "probe")

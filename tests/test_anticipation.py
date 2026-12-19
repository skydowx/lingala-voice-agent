"""Policy tests independent of audio services and credentials."""
import unittest
from agent.anticipation import compatible, hold_ms, worth_starting


class Anticipation(unittest.TestCase):
    def test_wait_for_affirmed_topic(self):
        self.assertFalse(worth_starting("Ce n'est pas le prix"))
        self.assertFalse(worth_starting("Le trajet est facile mais"))
        self.assertTrue(worth_starting("Ce n'est pas le prix, le trajet est difficile"))
        self.assertTrue(worth_starting("Je ne sais pas si je peux faire confiance"))

    def test_accept_compatible_completion_only(self):
        draft = "Je ne sais pas si je peux faire confiance"
        self.assertTrue(compatible(draft, draft + " aux informations sur les vaccins."))
        self.assertTrue(compatible(draft, draft + "."))
        for change in (" mais le problème est le prix", " non", " je voulais dire autre chose",
                       " kasi libota", " te", " stop", " à la radio", " sans preuve"):
            self.assertFalse(compatible(draft, draft + change), change)
        self.assertFalse(compatible("Ma famille a peur", "Ma famille n'a pas peur"))
        self.assertFalse(compatible("Je suis inquiet", "Je suis inquiète"))

    def test_hold_short_and_sensitive_answers(self):
        for phase in ("consent", "age"):
            self.assertGreater(hold_ms("Une réponse assez longue pour le seuil", phase), 1000)
        self.assertGreater(hold_ms("Nazali na mitungisi mpo na mangwele", "perception"), 1000)
        self.assertGreater(hold_ms("Le trajet est très facile pour moi mais", "perception"), 1000)
        self.assertEqual(hold_ms("La route est longue pour nous tous", "perception"), 800)

    def test_short_final_detail_and_unfinished_clauses(self):
        self.assertEqual(hold_ms("Expérience personnelle", "detail"), 920)
        for text in ("Oui", "Je pense", "Je veux savoir parce que", "Nalingi koyeba mpo na"):
            self.assertEqual(hold_ms(text, "detail"), 1180)

    def test_pause_during_correction_or_brief_concern(self):
        for fragment, phase, pause in [
            ("Pardon, je voulais dire le trajet.", "probe", 713),
            ("Nazalina mitungisi.", "influences", 960),
            ("Nazali na mitungisi.", "influences", 960),
        ]:
            self.assertGreater(hold_ms(fragment, phase), pause + 120)
        self.assertEqual(hold_ms("Pardon, je voulais dire le trajet. Le centre ya santé ezali mosika.", "probe"), 800)
        self.assertEqual(hold_ms("Nazali na mitungisi. Ma sœur a eu de la fièvre après son vaccin.", "influences"), 800)

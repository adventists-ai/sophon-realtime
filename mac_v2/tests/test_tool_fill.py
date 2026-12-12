"""The turn's language at a call (tool_fill.call_lang) and the optional fill line (fill_tag, fill_verdict). Standard library and
numpy; no MLX, no model. The calls are shaped like the ones a voice agent's consult tool gets: the user's question plus the model's
own English note in "context". Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lang_tag import _DE, _EN, tts_lang_of
from tool_config import ToolConfig
from tool_fill import FILL, FILL_MAX_S, call_lang, fill_tag, fill_verdict


def consult(question, context=None, **more):
    args = {"question": question, **more}
    if context is not None:
        args["context"] = context
    return {"id": "call_1", "name": "consult", "arguments": args}


# German questions with an English context note: joined, the note ties with the question or outvotes it
GERMAN_WITH_NOTE = [
    consult("Ist die Weinhandlung im Stadtmuseum heute mittag geöffnet?",
            "User asks if the wine shop in the city museum is open at noon today."),
    consult("Verkauft das Museum heute Karten?", "User asks in German whether the museum is selling tickets today."),
    consult("Was ist der aktuelle Kurs des DAX?", "User asks for the current DAX index value."),
]


class CallLanguage(unittest.TestCase):
    def test_the_users_words_decide_not_the_note(self):
        for c in GERMAN_WITH_NOTE:
            for conv in ("german", "english", None):
                with self.subTest(q=c["arguments"]["question"], conversation=conv):
                    self.assertEqual(call_lang(c, conv), "german")

    def test_control_joined_arguments_are_not_german(self):
        for c in GERMAN_WITH_NOTE:
            self.assertNotEqual(tts_lang_of(" ".join(c["arguments"].values()), None), "german")

    def test_a_switch_of_language_follows_the_question(self):
        self.assertEqual(call_lang(consult("What is the weather forecast for tomorrow?"), "german"), "english")
        self.assertEqual(call_lang(consult("Wie viele Tage hat ein Schaltjahr?"), "english"), "german")

    def test_a_tie_keeps_the_conversation_then_the_notes(self):
        self.assertEqual(call_lang(consult("Denver", "User wants the time in Denver."), "german"), "german")
        self.assertEqual(call_lang(consult("Denver", "User wants the time in Denver."), None), "english")
        self.assertEqual(call_lang(consult("Tokio"), "german"), "german")
        self.assertIsNone(call_lang(consult("Tokio"), None))
        self.assertEqual(call_lang({"arguments": "not a dict"}, "german"), "german")

    def test_other_notes_do_not_vote(self):
        c = {"arguments": {"question": "Wie spät ist es in Tokio?", "responseStyle": "brief, one sentence, the time only"}}
        self.assertEqual(call_lang(c, "english"), "german")
        c = {"arguments": {"query": "Öffnungszeiten Stadtmuseum heute", "context": "The user wants the opening hours today."}}
        self.assertEqual(call_lang(c, None), "german")              # no "question": every argument that is not a note

    def test_first_person_requests(self):
        # a conversation's first request may have no other German word ("Ruf meinen Bruder an."); first-person pronouns decide it
        for q in ("Erinner mich daran.", "Ruf mich an.", "Hilf mir.", "Ruf meinen Bruder an.", "Schick uns die Adresse."):
            self.assertEqual(call_lang(consult(q), None), "german", q)
        for q in ("Remind me about it.", "Call my brother.", "Wake me at seven.", "Show me my calendar.", "Let me know."):
            self.assertEqual(call_lang(consult(q), None), "english", q)

    def test_the_word_lists_share_no_word(self):
        self.assertFalse(_DE & _EN)


class FillLine(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(ToolConfig().call_fill)
        self.assertTrue(ToolConfig.from_env({"SOPHON_TOOL_FILL": "1"}).call_fill)

    def test_lines_and_tags(self):
        self.assertEqual(set(FILL), {"english", "german", "chinese"})
        self.assertEqual(fill_tag("german"), "german")
        self.assertEqual(fill_tag(None, "german"), "german")
        self.assertEqual(fill_tag("french", "french"), "english")

    def test_clip_verdict(self):
        sr = 24000
        speech = (0.3 * np.sin(np.arange(int(1.2 * sr)) / 7.0)).astype(np.float32)
        quiet = np.zeros(int(2.0 * sr), np.float32)
        clip, why = fill_verdict(np.concatenate([speech, quiet]), {"hit_cap": True})       # a late end: speech, then silence
        self.assertIsNotNone(clip, why)
        self.assertLess(len(clip) / sr, 1.5)
        clip, why = fill_verdict(np.concatenate([quiet[:sr // 2], speech, speech, speech]), {"hit_cap": True})
        self.assertIsNone(clip, why)                                                     # still voiced at the bound
        clip, why = fill_verdict(np.tile(speech, 3), {"hit_cap": False})
        self.assertIsNone(clip, why)                                                     # longer than FILL_MAX_S
        self.assertGreater(3.6, FILL_MAX_S)
        self.assertIsNone(fill_verdict(None, None)[0])


if __name__ == "__main__":
    unittest.main()

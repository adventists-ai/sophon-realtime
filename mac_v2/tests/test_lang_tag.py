"""The codec language tag per utterance (lang_tag.tts_lang_of, used by engine.py): English, German, Chinese, mixed text, and text
that decides nothing. Standard library only: no MLX, no model. Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lang_tag import _DE, _EN, tts_lang_of


class LangTag(unittest.TestCase):
    def tag(self, text, expected, defaults=("english", "german", "chinese")):
        for d in defaults:
            with self.subTest(text=text, default=d):
                self.assertEqual(tts_lang_of(text, d), expected)

    def test_german_without_umlauts(self):
        for t in ("Morgen hast du um zehn einen Termin mit Anna.", "Das ist kein Problem.", "Ich schaue gleich nach.",
                  "Ja, gerne.", "Ich bin am Bahnhof.", "Was ist das?"):
            self.tag(t, "german")

    def test_german_with_umlauts(self):
        self.tag("Dein Zug fährt um sieben Uhr.", "german")
        self.tag("Es dauert fünf Minuten.", "german")

    def test_english(self):
        for t in ("Your train leaves at seven.", "I am in the kitchen.", "Um, let me check.", "It's on your calendar for tomorrow."):
            self.tag(t, "english")

    def test_english_with_german_names(self):
        self.tag("Your meeting with Anna in München is at three.", "english")
        self.tag("Anna is driving to München tomorrow.", "english")
        self.tag("Meet Jürgen at the Bamberg station.", "english")

    def test_chinese(self):
        self.tag("你明天下午三点有一个会议。", "chinese")
        self.tag("好的，我帮你查一下。", "chinese")

    def test_mixed_chinese_and_english(self):
        self.tag("你和 Anna 明天在 München 见面。", "chinese")
        self.tag("OpenClaw 已经帮你发了消息。", "chinese")
        self.tag("Your meeting with 王伟 is at three in the afternoon.", "english")

    def test_text_that_decides_nothing_keeps_the_default(self):
        for t in ("", "   ", "15:30", "3, 2, 1.", "OK.", "Anna.", "München."):
            for d in ("english", "german", "chinese"):
                with self.subTest(text=t, default=d):
                    self.assertEqual(tts_lang_of(t, d), d)

    def test_the_word_lists_share_no_word(self):
        self.assertEqual(_DE & _EN, set())
        for w in ("in", "was", "am", "um", "an", "will", "so"):           # words both languages use
            with self.subTest(word=w):
                self.assertNotIn(w, _DE | _EN)


if __name__ == "__main__":
    unittest.main()

"""Early line (ToolConfig.early_fill: on_call fires while the call's arguments are decoded). Off by default.
Offline; the decode tests need MLX for the fake LM's logits.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import unittest
from unittest import mock

from test_tool_decision import NO_MLX, PlainTok, ScriptLM, arg, call_text, speech_stream
from tool_config import ToolConfig
from v2_tools import early_question

CALL = call_text(arg("query", "Wann öffnet die Residenz morgen?") + "\n" + arg("count", "3"))   # TOOLS: query, count
MSGS = [{"role": "user", "content": "q"}]
ON = ToolConfig(early_fill="2")


class EarlyQuestionTests(unittest.TestCase):
    def test_partial_question(self):
        self.assertEqual(early_question("<tool_call>\n<function=x>\n"), ("", False))
        self.assertEqual(early_question("<tool_call>\n<function=x>\n<parameter=question>\nWann öff"), ("Wann öff", False))
        self.assertEqual(early_question("<tool_call>\n<function=x>\n<parameter=question>\nWann öffnet\n</param"),
                         ("Wann öffnet", False))
        self.assertEqual(early_question("<function=x>\n<parameter=question>\nWann öffnet\n</parameter>"), ("Wann öffnet", True))
        self.assertEqual(early_question("<function=x>\n<parameter=context>\nThe user\n</parameter>\n<parameter=question>\nWhen"),
                         ("When", False))                                      # the question, not the first parameter
        self.assertEqual(early_question("<function=x>\n<parameter=query>\nsunset Würz"), ("sunset Würz", False))


class ConfigTests(unittest.TestCase):
    def test_values(self):
        from tool_config import early_words
        for v in ("off", "OFF", "0", "false", "False", "no", "none", "", " ", "-3", "-1", "two", "1.5", None):
            self.assertIsNone(early_words(v), v)
        self.assertEqual(early_words("first"), 0)
        self.assertEqual(early_words(" First "), 0)
        self.assertEqual(early_words("1"), 1)
        self.assertEqual(early_words("2"), 2)
        self.assertEqual(early_words(" 3 "), 3)

    def test_default_off_and_env(self):
        self.assertEqual(ToolConfig().early_fill, "off")
        self.assertEqual(ToolConfig.from_env({}).early_fill, "off")
        self.assertEqual(ToolConfig.from_env({"SOPHON_EARLY_FILL": "2"}).early_fill, "2")
        self.assertEqual(ToolConfig.from_env({"SOPHON_EARLY_FILL": "first"}).early_fill, "first")


@unittest.skipIf(NO_MLX, NO_MLX or "")
class EarlyFillDecodeTests(unittest.TestCase):
    def decide(self, cfg, reply=CALL):
        b = ScriptLM(reply, tok=PlainTok(), config=cfg)
        got = []
        sp, _ = speech_stream()
        call, answer, spoke = b.decide_stream(MSGS, [], lambda: False, speech=sp, on_call=lambda q: got.append(q))
        return b, call, got

    def test_fires_after_two_question_words(self):
        # the fake tokenizer has one token per character, so the token cap is lifted here (a real call's markup is ~15 tokens)
        import v2_tools
        with mock.patch.object(v2_tools, "EARLY_FILL_MAX_TOKENS", 10_000):
            b, call, got = self.decide(ON)
        self.assertIsNotNone(call)
        self.assertEqual(len(got), 1)                                        # once
        self.assertEqual(got[0].split()[:2], ["Wann", "öffnet"])
        self.assertIn("early_fill_at", b.timing_log[-1])

    def test_token_cap_fires_without_question_words(self):
        import v2_tools
        with mock.patch.object(v2_tools, "EARLY_FILL_MAX_TOKENS", 5):
            b, call, got = self.decide(ON)
        self.assertEqual(got, [""])                                          # before the question started: conversation language
        self.assertIsNotNone(call)

    def test_first_fires_at_once(self):
        b, call, got = self.decide(ToolConfig(early_fill="first"))
        self.assertEqual(got, [""])
        self.assertIsNotNone(call)

    def test_zero_false_no_none_negative_are_off(self):
        for v in ("0", "false", "no", "none", "-2", ""):
            b, call, got = self.decide(ToolConfig(early_fill=v))
            self.assertEqual(got, [], v)
            self.assertIsNotNone(call)

    def test_off_by_default(self):
        b, call, got = self.decide(ToolConfig())
        self.assertEqual(got, [])
        self.assertIsNotNone(call)
        self.assertNotIn("early_fill_at", b.timing_log[-1])

    def test_fires_also_for_a_call_that_then_does_not_parse(self):
        bad = CALL.replace("<function=lookup>", "<function=nosuchtool>")
        b, call, got = self.decide(ToolConfig(early_fill="first"), reply=bad)
        self.assertEqual(got, [""])                                          # the caller then says the fallback reply
        self.assertIsNone(call)

    def test_not_for_speech(self):
        b, call, got = self.decide(ON, reply="Hello! How can I help?")
        self.assertEqual(got, [])
        self.assertIsNone(call)

    def test_not_for_the_thinker(self):
        b, call, got = self.decide(ToolConfig(early_fill="first", decider="thinker"), reply="<think>x</think>" + CALL)
        self.assertEqual(got, [])
        self.assertIsNotNone(call)


if __name__ == "__main__":
    unittest.main()

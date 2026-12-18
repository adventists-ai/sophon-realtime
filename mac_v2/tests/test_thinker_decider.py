"""Thinker-decided turns (ToolConfig.decider "thinker", SOPHON_TOOL_DECIDER=thinker): offline, fake LM (characters are tokens).
The decoding tests need MLX for the fake LM's logits and are skipped without it.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
    NO_MLX = None
except ImportError as exc:                       # MLX is only installable on Apple silicon
    NO_MLX = "needs MLX for the fake model's logits: " + str(exc)

from test_tool_decision import PlainTok, ScriptLM, arg, call_text, speech_stream   # noqa: E402
from tool_config import ToolConfig                                                 # noqa: E402

THINK = "The user asks about their own calendar, so I need the tool.</think>\n\n"
CALL = call_text(arg("query", "dentist appointment"))


def decide(reply, budget=1200, speech=True, cautious=False):
    b = ScriptLM(reply, config=ToolConfig(decider="thinker", thinker_max_tokens=budget), tok=PlainTok())
    sp, texts = speech_stream() if speech else (None, [])
    call, answer, spoke = b.decide_stream([{"role": "user", "content": "x"}], [], lambda: False, speech=sp, cautious=cautious)
    return b, call, answer, spoke, texts


class Config(unittest.TestCase):
    def test_first_token_by_default(self):
        self.assertEqual(ToolConfig().decider, "first")
        self.assertEqual(ToolConfig.from_env({"SOPHON_TOOL_DECIDER": "thinker"}), ToolConfig(decider="thinker"))
        with self.assertRaises(ValueError):
            ToolConfig(decider="both")
        with self.assertRaises(ValueError):
            ToolConfig(thinker_max_tokens=0)


@unittest.skipIf(NO_MLX, NO_MLX or "")
class Thinker(unittest.TestCase):
    def test_renders_with_thinking_low_effort_and_the_tools(self):
        b, *_ = decide(THINK + CALL)
        kw = b.tpl_calls[0]
        self.assertTrue(kw["enable_thinking"]); self.assertEqual(kw["reasoning_effort"], "low"); self.assertTrue(kw["tools"])

    def test_call_after_the_thought(self):
        b, call, answer, spoke, texts = decide(THINK + CALL)
        self.assertEqual(call["name"], "lookup"); self.assertEqual(call["arguments"], {"query": "dentist appointment"})
        self.assertEqual(answer, ""); self.assertFalse(spoke); self.assertEqual(texts, [])
        self.assertEqual(b.timing_log[-1]["think_tokens"], len(THINK.split("</think>")[0]) + len("</think>"))

    def test_the_thought_is_never_spoken(self):
        b, call, answer, spoke, texts = decide("Paris is the capital.</think>\n\nIt is Paris.")
        self.assertIsNone(call); self.assertEqual(answer, "It is Paris.")
        self.assertNotIn("capital", "".join(texts))

    def test_speech_streams_after_the_thought(self):
        b, call, answer, spoke, texts = decide("Greeting.</think>\n\nHello there, nice to hear from you. How are you?")
        self.assertIsNone(call); self.assertTrue(spoke); self.assertTrue(texts)

    def test_a_call_after_words_is_not_sent(self):
        b, call, answer, spoke, texts = decide(THINK + "Let me look that up for you now. " + CALL)
        self.assertIsNone(call)
        self.assertFalse(any("<" in t for t in texts))

    def test_a_thought_cut_by_the_budget_gives_nothing(self):
        b, call, answer, spoke, texts = decide("x" * 50 + "</think>" + CALL, budget=20)
        self.assertIsNone(call); self.assertEqual(answer, "")
        self.assertTrue(b.timing_log[-1]["thought_cut"])

    def test_an_invalid_call_is_neither_sent_nor_spoken(self):
        b, call, answer, spoke, texts = decide(THINK + call_text(arg("nope", "x")))
        self.assertIsNone(call); self.assertEqual(answer, "")

    def test_while_a_call_is_pending_the_first_token_decides(self):
        b, call, answer, spoke, texts = decide("Sure, take your time.", cautious=True)
        self.assertFalse(b.tpl_calls[0]["enable_thinking"])
        self.assertIsNone(call); self.assertEqual(answer, "Sure, take your time.")

    def test_cancel_during_the_thought(self):
        b = ScriptLM("thinking for a while</think>" + CALL, config=ToolConfig(decider="thinker"), tok=PlainTok())
        sp, texts = speech_stream()
        n = {"i": 0}

        def cancelled():
            n["i"] += 1
            return n["i"] > 5
        aborted = []
        orig = sp.abort
        sp.abort = lambda why: (aborted.append(why), orig(why))
        call, answer, spoke = b.decide_stream([{"role": "user", "content": "x"}], [], cancelled, speech=sp)
        self.assertIsNone(call); self.assertEqual(aborted, ["cancelled"]); self.assertEqual(texts, [])


if __name__ == "__main__":
    unittest.main()

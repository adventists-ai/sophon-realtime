"""A call written after a spoken lead-in is taken (ToolConfig.promise_call "1", lookup_promise.lead_in, v2_tools._lead_in_result).
Offline (fake LM, no model); the decode tests need MLX for the fake LM's logits and are skipped without it.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import unittest
import unittest.mock

import numpy as np

import lookup_promise
from test_tool_decision import NO_MLX, TC, PlainTok, ScriptLM, ScriptTok, arg, call_text, speech_stream
from tool_config import ToolConfig
from v2_tools import spoken

CALL = call_text(arg("query", "When does the Residenz in Würzburg open tomorrow?"))
MSGS = [{"role": "user", "content": "q"}]
LEAD = ToolConfig(promise_call="1")                 # SOPHON_PROMISE_CALL=1: a call the model wrote after a lead-in
REST = "\n<function=lookup>\n" + arg("query", "x") + "\n</function>\n</tool_call>"


class ForcedLM(ScriptLM):
    """ScriptLM whose reply ends (EOS) after the scripted speech. If <tool_call> were ever fed after it in one multi-token step
    (a forced call), the reply would continue with `call_rest`; fed_forced records such feeds, so a test can show there are none."""

    def __init__(self, reply, call_rest="", config=None):
        super().__init__(reply, call_rest=call_rest, config=config, tok=ScriptTok())
        self.forced = None
        self.fed_forced = []

    def fwd(self, cache, ids, E=None):
        import mlx.core as mx
        if len(ids) > 1 and TC in ids:
            self.fed_forced.append(list(ids))
            self.forced = 0
        elif self.forced is not None and len(ids) == 1:
            self.forced += 1
        if self.forced is None:
            return super().fwd(cache, ids, E)
        lg = np.full(0x3000, -1e9, np.float32)
        rest = self.call_rest
        lg[ord(rest[self.forced]) if self.forced < len(rest) else 0] = 0.0
        return mx.array(lg)


class LeadInTextTests(unittest.TestCase):
    def test_lead_in_stays_loose(self):
        # path 1 (the model wrote the call itself): as in dd2ccdc, the words were being spoken anyway
        for s in ("Sure.", "Let me check.", "Klar!", "Hold on.", "I can't see your calendar directly, but I can check it for you."):
            self.assertTrue(lookup_promise.lead_in(s), s)
        for s in ("It opens at nine.", "The Residenz opens at 9. ", "Die Festung ist über 800 Jahre alt, aber ich schaue gern nach."):
            self.assertFalse(lookup_promise.lead_in(s), s)

class ConfigTests(unittest.TestCase):
    def test_default_off_and_one_value(self):
        from tool_config import promise_mode
        self.assertEqual(ToolConfig().promise_call, "off")
        self.assertIsNone(promise_mode(ToolConfig.from_env({}).promise_call))
        for v in ("0", "off", "true", "yes", "2", "forced", "force", "", "lead"):
            self.assertIsNone(promise_mode(ToolConfig.from_env({"SOPHON_PROMISE_CALL": v}).promise_call), v)
        self.assertEqual(promise_mode(ToolConfig.from_env({"SOPHON_PROMISE_CALL": "1"}).promise_call), "lead")
        self.assertEqual(promise_mode(" 1 "), "lead")


@unittest.skipIf(NO_MLX, NO_MLX or "")
class LeadInCallTests(unittest.TestCase):
    def decide(self, b, cautious=False):
        sp, texts = speech_stream()
        call, answer, spoke = b.decide_stream(MSGS, [], lambda: False, speech=sp, cautious=cautious)
        return call, answer, spoke, "".join(texts), b.timing_log[-1]

    def test_call_after_a_spoken_promise_is_taken(self):
        b = ScriptLM("Let me check that for you." + CALL, tok=PlainTok(), config=LEAD)
        call, answer, spoke, said, T = self.decide(b)
        self.assertIsNotNone(call)
        self.assertEqual(call["arguments"]["query"], "When does the Residenz in Würzburg open tomorrow?")
        self.assertEqual(answer, "")
        self.assertTrue(spoke)
        self.assertEqual(said.strip(), "Let me check that for you.")      # the promise is said to its end
        self.assertEqual(T["lead_in"], "continued")

    def test_off_keeps_the_old_drop(self):
        b = ScriptLM("Let me check that for you." + CALL, tok=PlainTok(), config=ToolConfig(promise_call="off"))
        call, answer, spoke, said, T = self.decide(b)
        self.assertIsNone(call)
        self.assertNotIn("lead_in", T)
        self.assertEqual(T["mode"], "speech+call")

    def test_call_after_an_answer_is_still_dropped(self):
        b = ScriptLM("The Residenz opens at 9 tomorrow." + CALL, tok=PlainTok(), config=LEAD)
        call, answer, spoke, said, T = self.decide(b)
        self.assertIsNone(call)
        self.assertEqual(T["mode"], "speech+call")
        self.assertTrue(answer.startswith("The Residenz opens"))

    def test_not_while_a_call_is_unanswered(self):
        b = ScriptLM("Let me check that for you." + CALL, tok=PlainTok(), config=LEAD)
        call, *_ = self.decide(b, cautious=True)
        self.assertIsNone(call)

    def test_cut_call_after_a_promise_gives_no_call_and_the_promise_as_answer(self):
        b = ScriptLM("Let me check that for you." + CALL[:30], tok=PlainTok(), config=LEAD)
        call, answer, spoke, said, T = self.decide(b)
        self.assertIsNone(call)
        self.assertEqual(answer, "Let me check that for you.")
        self.assertFalse(T["lead_in_call"])

    def test_ordinary_reply_gets_no_forced_call(self):
        b = ForcedLM("Hello! How can I help?", call_rest=REST, config=LEAD)
        call, answer, spoke, said, T = self.decide(b)
        self.assertIsNone(call)
        self.assertEqual(b.fed_forced, [])
        self.assertNotIn("lead_in", T)

    def test_no_declared_tools_no_call_after_a_promise(self):
        b = ScriptLM("Let me check that for you." + CALL, tok=PlainTok(), config=LEAD)
        b.tool_specs = {}
        call, *_ = self.decide(b)
        self.assertIsNone(call)

    def test_thinker_path_takes_the_call_after_a_promise(self):
        b = ScriptLM("<think>x</think>Let me check that for you." + CALL, tok=PlainTok(),
                     config=ToolConfig(decider="thinker", promise_call="1"))
        call, answer, spoke, said, T = self.decide(b)
        self.assertIsNotNone(call)
        self.assertTrue(spoke)
        self.assertEqual(T["lead_in"], "continued")



@unittest.skipIf(NO_MLX, NO_MLX or "")
class SwitchOffTests(unittest.TestCase):
    """With the switch off (default) the decision is the first-token decision exactly: the promise patterns are never read."""

    def setUp(self):
        def boom(*a, **k):
            raise AssertionError("lookup_promise used with promise_call off")
        self.patches = [unittest.mock.patch.object(lookup_promise, n, boom) for n in ("lead_in", "ends_with_promise", "_lead_promise")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def run_one(self, b):
        sp, texts = speech_stream()
        call, answer, spoke = b.decide_stream(MSGS, [], lambda: False, speech=sp)
        return call, answer, "".join(texts), b.timing_log[-1]

    def test_off_never_reads_the_patterns(self):
        rest = REST
        self.assertEqual(ToolConfig().promise_call, "off")
        call, answer, said, T = self.run_one(ScriptLM("Let me check that for you." + CALL, tok=PlainTok()))
        self.assertIsNone(call); self.assertEqual(T["mode"], "speech+call"); self.assertNotIn("lead_in", T)
        b = ForcedLM("Let me check that for you.", call_rest=rest)
        call, answer, said, T = self.run_one(b)
        self.assertIsNone(call); self.assertEqual(b.fed_forced, []); self.assertEqual(answer, "Let me check that for you.")
        b = ForcedLM("Let me check that for you. It opens at 9 AM.", call_rest=rest)
        call, answer, said, T = self.run_one(b)
        self.assertIsNone(call); self.assertEqual(b.fed_forced, []); self.assertIn("9 AM", said)
        call, *_ = self.run_one(ScriptLM("<think>x</think>Let me check that for you." + CALL, tok=PlainTok(),
                                         config=ToolConfig(decider="thinker")))
        self.assertIsNone(call)
        call, *_ = self.run_one(ScriptLM(CALL, tok=PlainTok()))                 # a call as the first token is taken as before
        self.assertIsNotNone(call)


@unittest.skipIf(NO_MLX, NO_MLX or "")
class LeadOnlyTests(unittest.TestCase):
    """SOPHON_PROMISE_CALL=1: a call the model wrote after a lead-in is taken; nothing is ever forced."""

    def run_one(self, b):
        sp, texts = speech_stream()
        call, answer, spoke = b.decide_stream(MSGS, [], lambda: False, speech=sp)
        return call, answer, "".join(texts), b.timing_log[-1]

    def test_the_call_after_a_lead_in_is_taken(self):
        call, answer, said, T = self.run_one(ScriptLM("Let me check that for you." + CALL, tok=PlainTok(), config=LEAD))
        self.assertIsNotNone(call); self.assertEqual(T["lead_in"], "continued")

    def test_never_forces(self):
        rest = REST
        for reply in ("Let me check that for you.", "Let me check that for you. It opens at 9 AM.",
                      "I can't see your calendar directly, but I can check it for you."):
            b = ForcedLM(reply, call_rest=rest, config=LEAD)
            call, answer, said, T = self.run_one(b)
            self.assertIsNone(call, reply); self.assertEqual(b.fed_forced, [], reply); self.assertNotIn("lead_in", T)
            self.assertEqual(said.strip(), reply)                        # said in full, as with the switch off
        b = ScriptLM("<think>x</think>Let me check that for you.", tok=PlainTok(), config=ToolConfig(decider="thinker", promise_call="1"))
        call, *_ = self.run_one(b)
        self.assertIsNone(call)


@unittest.skipIf(NO_MLX, NO_MLX or "")
class UndeclaredTests(unittest.TestCase):
    def test_call_to_an_undeclared_function_after_a_promise_is_not_sent(self):
        bad = CALL.replace("<function=lookup>", "<function=nosuchtool>")
        self.assertNotEqual(bad, CALL)
        b = ScriptLM("Let me check that for you." + bad, tok=PlainTok(), config=LEAD)
        sp, texts = speech_stream()
        call, answer, spoke = b.decide_stream(MSGS, [], lambda: False, speech=sp)
        self.assertIsNone(call)
        self.assertEqual(answer, "Let me check that for you.")
        self.assertFalse(b.timing_log[-1]["lead_in_call"])


@unittest.skipIf(NO_MLX, NO_MLX or "")
class SpeechStreamTests(unittest.TestCase):
    def test_the_lead_in_is_spoken_to_its_end_and_the_call_dispatched(self):
        from test_tool_speech import FakeLM, make
        reply = ("Let me look that up for you right now\n<tool_call>\n<function=consult>\n<parameter=question>\n"
                 "What is on Friday?\n</parameter>\n</function>\n</tool_call>")
        b = FakeLM(reply)
        b.tool_config = LEAD
        sp, tk, emitted, texts = make(b)
        call, answer, spoke = b.decide_stream([], [], lambda: False, speech=sp)
        self.assertEqual(call["arguments"], {"question": "What is on Friday?"})
        self.assertTrue(spoke); self.assertFalse(sp.aborted)
        self.assertIn("finish", tk.events)
        self.assertFalse(any("<" in p for p in tk.pushes))
        self.assertFalse(any("<" in t for t in texts))


if __name__ == "__main__":
    unittest.main()

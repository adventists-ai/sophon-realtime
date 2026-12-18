"""Tool decision: prefix cache, streamed decode, first-token call decision, result pass and prompt.
Offline (fake LM, no model). The tests that decode need MLX for the fake LM's logits and are skipped without it.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
    NO_MLX = None
except ImportError as exc:                       # MLX is only installable on Apple silicon
    NO_MLX = "needs MLX for the fake model's logits: " + str(exc)
import math
import unittest

import numpy as np

from test_tool_speech import Clock, FakeTalker, SpeakBrain
from tool_config import ToolConfig
from tool_speech import PlaybackClock, SpeechStream
from v2_tools import GUIDE, ToolBrainMixin, normalize_tools

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["query"]}}}]
TC = 0x2000          # the fake tokenizer's single <tool_call> token


def call_text(body, name="lookup"):
    return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"


def arg(name, value):
    return f"<parameter={name}>\n{value}\n</parameter>"


# ---------------------------------------------------------------- fakes
class FakeTok:
    def decode(self, ids): return "".join(chr(i) for i in ids)


class CacheLM(ToolBrainMixin):
    """Characters are tokens. fwd() records how many tokens were prefilled and scripts the reply char by char."""
    AUD = 1; EOS = {0}

    def __init__(self, reply):
        self.lm = object(); self.tok = FakeTok(); self.reply = reply; self.fed = 0; self.pos = 0

    def enc(self, s): return [ord(c) for c in s]
    def _fresh_cache(self, lm): return {"n": 0}
    def cp(self, c): return dict(c)

    def fwd(self, cache, ids, E=None):
        cache["n"] += len(ids); self.fed += len(ids)
        import mlx.core as mx
        lg = np.zeros(0x3000, np.float32)
        nxt = ord(self.reply[self.pos]) if self.pos < len(self.reply) else 0
        lg[nxt] = 1.0
        return mx.array(lg)


class ScriptTok:
    def decode(self, ids): return "".join("<tool_call>" if i == TC else chr(i) for i in ids)
    def encode(self, s, add_special_tokens=False): return [TC] if s == "<tool_call>" else [ord(c) for c in s]


class ScriptLM(ToolBrainMixin):
    """Characters are tokens; "PROMPT" is prefilled in one call, every single-token fwd is a decode step. tpl() records
    its arguments. With `p`, the first decode step puts probability p on the <tool_call> token (the rest on the
    scripted speech); after a call token the reply follows `call_rest`."""
    AUD = 1; EOS = {0}

    def __init__(self, reply, p=None, call_rest="", config=None, tok=None):
        self.lm = object(); self.tok = tok or ScriptTok(); self.reply = reply; self.p = p; self.call_rest = call_rest
        self.out = []; self.tpl_calls = []
        self.tool_schemas, self.tool_specs = normalize_tools(TOOLS)
        self.tool_instructions = ""
        if config is not None:
            self.tool_config = config

    def tpl(self, messages, **kw):
        self.tpl_calls.append(dict(kw, messages=messages)); return "PROMPT"

    def enc(self, s): return [ord(c) for c in s]
    def _fresh_cache(self, lm): return {"n": 0}
    def cp(self, c): return dict(c)

    def fwd(self, cache, ids, E=None):
        import mlx.core as mx
        if len(ids) == 1:
            self.out.append(ids[0])
        lg = np.full(0x3000, -1e9, np.float32)
        if self.out and self.out[0] == TC:
            script, i = self.call_rest, len(self.out) - 1
        else:
            script, i = self.reply, len(self.out)
        lg[ord(script[i]) if i < len(script) else 0] = 0.0
        if not self.out and self.p is not None:
            lg[TC] = math.log(self.p / (1 - self.p))
        return mx.array(lg)


def speech_stream():
    talker = FakeTalker(); texts = []
    sp = SpeechStream(SpeakBrain(), lambda a: None, lambda: False, on_text=texts.append, lang="english",
                      clock=PlaybackClock(now=Clock()), lang_of=lambda text, default: default, talker=lambda: talker)
    return sp, texts


def run_stream(reply, budget=400):
    b = ScriptLM(reply, tok=PlainTok())
    sp, texts = speech_stream()
    cache, lg, _ = b._prefill("PROMPT", [], lambda: False, [])
    text, complete, mode = b._stream(cache, lg, lambda: False, budget, speech=sp)
    return text, complete, mode, texts


class PlainTok:
    def decode(self, ids): return "".join(chr(i) for i in ids)
    def encode(self, s, add_special_tokens=False): return [ord(c) for c in s]


# ---------------------------------------------------------------- prefix cache
@unittest.skipIf(NO_MLX, NO_MLX or "")
class PrefixCacheTests(unittest.TestCase):
    def test_prefix_cache_reuses_prefix(self):
        b = CacheLM("x")
        p1 = "SYSTEM" * 50 + "<|im_start|>user U1<|im_end|>" + "<|im_start|>assistant"
        c, lg, reused = b._prefill(p1, [], lambda: False, [p1.find("<|im_start|>user"), p1.rfind("<|im_start|>assistant")])
        self.assertEqual(reused, 0); first = b.fed
        p2 = p1[:p1.rfind("<|im_start|>assistant")] + "<|im_start|>assistant A1<|im_end|><|im_start|>user U2<|im_end|><|im_start|>assistant"
        b.fed = 0
        c, lg, reused = b._prefill(p2, [], lambda: False, [p2.find("<|im_start|>user"), p2.rfind("<|im_start|>assistant")])
        self.assertEqual(reused, p1.rfind("<|im_start|>assistant"))
        self.assertEqual(b.fed, len(p2) - reused)
        self.assertLess(b.fed, first)

    def test_snapshot_not_mutated(self):
        b = CacheLM("x"); p = "S" * 10 + "<|im_start|>user u<|im_end|><|im_start|>assistant"
        b._prefill(p, [], lambda: False, [p.find("<|im_start|>user")])
        snap = b._pc[0][1]["n"]
        b._prefill(p, [], lambda: False, [])
        self.assertEqual(b._pc[0][1]["n"], snap)


# ---------------------------------------------------------------- streamed decode
@unittest.skipIf(NO_MLX, NO_MLX or "")
class StreamTests(unittest.TestCase):
    def test_speech_streams_in_chunks(self):
        body = "Sure, I can help with that. Your train leaves at 7:42. Bye."
        text, complete, mode, texts = run_stream(body)
        self.assertEqual(mode, "speech"); self.assertTrue(complete)
        self.assertGreaterEqual(len(texts), 2)
        self.assertEqual("".join(texts).strip(), body)

    def test_call_never_spoken(self):
        text, complete, mode, texts = run_stream(
            '<tool_call>\n<function=consult>\n<parameter=question>\nWhat is on Friday?\n</parameter>\n</function>\n</tool_call>more')
        self.assertEqual(mode, "call"); self.assertTrue(complete); self.assertEqual(texts, [])
        self.assertTrue(text.endswith("</tool_call>"))

    def test_partial_tool_prefix_waits(self):
        _, _, mode, texts = run_stream("<tool_call>")
        self.assertEqual(mode, "call"); self.assertEqual(texts, [])

    def test_budget_cut_speaks_only_complete_sentences(self):
        _, complete, mode, texts = run_stream("One two three four. Five six seven eight nine ten eleven", budget=40)
        self.assertFalse(complete); self.assertEqual("".join(texts).strip(), "One two three four.")


@unittest.skipIf(NO_MLX, NO_MLX or "")
class BandTests(unittest.TestCase):
    """The first-token decision inside _stream."""
    def _brain(self, p):
        import mlx.core as mx
        b = CacheLM("Sure thing. Done.")
        b.tok.encode = lambda s, **k: [0x2000]
        def fwd(cache, ids, E=None):
            cache["n"] += len(ids); lg = np.full(0x3000, -1e9, np.float32)
            nxt = ord(b.reply[b.pos]) if b.pos < len(b.reply) else 0
            # put probability p on the call token and the rest on the scripted next char
            lg[nxt] = 0.0; lg[0x2000] = float(np.log(p / (1 - p))) if 0 < p < 1 else -1e9
            return mx.array(lg)
        b.fwd = fwd
        return b

    def run_band(self, p):
        b = self._brain(p); info = {}
        cache, lg, _ = b._prefill("P", [], lambda: False, [])
        return b._stream(cache, lg, lambda: False, 50, call_p=(0.02, 0.2), info=info), info

    def test_low_p_speaks(self):
        (text, complete, mode), info = self.run_band(0.001); self.assertEqual(mode, "speech")

    def test_band_is_uncertain(self):
        (text, complete, mode), info = self.run_band(0.06); self.assertEqual(mode, "uncertain"); self.assertEqual(text, "")

    def test_high_p_forces_call(self):
        (text, complete, mode), info = self.run_band(0.3); self.assertTrue(info.get("forced_call")); self.assertEqual(ord(text[0]), 0x2000)


# ---------------------------------------------------------------- decide_stream
CALL_REST = "\n<function=lookup>\n<parameter=query>\nweather\n</parameter>\n</function>\n</tool_call>"


@unittest.skipIf(NO_MLX, NO_MLX or "")
class DecideTests(unittest.TestCase):
    def decide(self, p, cautious=False, config=None):
        b = ScriptLM("Sure thing.", p=p, call_rest=CALL_REST, config=config)
        return b, b.decide_stream([], [], lambda: False, cautious=cautious)

    def test_outside_a_pending_call_any_p_from_call_p_is_a_call(self):
        _, (call, answer, spoke) = self.decide(0.06)
        self.assertEqual((call["name"], call["arguments"]), ("lookup", {"query": "weather"}))
        self.assertEqual(answer, "")

    def test_pending_call_band_is_talk(self):
        b, (call, answer, spoke) = self.decide(0.06, cautious=True)
        self.assertIsNone(call); self.assertEqual(answer, "Sure thing.")
        self.assertTrue(b.timing_log[-1].get("cautious"))

    def test_pending_call_high_p_is_a_call(self):
        _, (call, answer, _) = self.decide(0.3, cautious=True)
        self.assertEqual(call["name"], "lookup")

    def test_low_p_is_talk(self):
        _, (call, answer, _) = self.decide(0.001)
        self.assertIsNone(call); self.assertEqual(answer, "Sure thing.")

    def test_call_force_band_is_redecided_with_thinking(self):
        b, (call, answer, spoke) = self.decide(0.06, config=ToolConfig(call_force=0.2))
        self.assertIsNone(call); self.assertEqual(answer, "Sure thing."); self.assertFalse(spoke)
        self.assertEqual(b.timing_log[-1]["mode"], "rethink-speech")
        self.assertEqual([c["enable_thinking"] for c in b.tpl_calls], [False, True])

    def test_think_config_decides_with_thinking(self):
        b, _ = self.decide(0.001, config=ToolConfig(think=True))
        self.assertTrue(b.tpl_calls[0]["enable_thinking"])

    def test_cut_plain_answer_keeps_only_complete_sentence(self):
        b = ScriptLM("This is complete. Unfinished", tok=PlainTok(), config=ToolConfig(decide_max_tokens=20))
        self.assertEqual(b.decide_stream([], [], lambda: False)[:2], (None, "This is complete."))

    def test_partial_or_mixed_call_never_dispatches(self):
        full = call_text(arg("query", "calendar"))
        for budget, raw in [(len(full) - 2, full), (384, "Let me check. " + full)]:
            with self.subTest(raw=raw):
                b = ScriptLM(raw, tok=PlainTok(), config=ToolConfig(decide_max_tokens=budget))
                self.assertEqual(b.decide_stream([], [], lambda: False)[:2], (None, ""))


# ---------------------------------------------------------------- result pass and prompt
@unittest.skipIf(NO_MLX, NO_MLX or "")
class ResultPassTests(unittest.TestCase):
    CALL = {"id": "call_1", "name": "lookup", "arguments": {"query": "a<b", "count": 3}}

    def test_result_pass_renders_the_tool_schema(self):
        b = ScriptLM("Done.", tok=PlainTok())
        answer, _ = b.format_result_stream([], [], self.CALL, "x", lambda: False)
        self.assertEqual(answer, "Done.")
        kw = b.tpl_calls[-1]
        self.assertIs(kw["tools"], b.tool_schemas)
        self.assertFalse(kw["enable_thinking"])
        args = kw["messages"][0]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(args, {"query": "a&lt;b", "count": 3})            # strings escaped, numbers kept
        self.assertEqual(kw["messages"][1], {"role": "tool", "content": "x"})

    def test_result_pass_without_schema_when_configured(self):
        b = ScriptLM("Done.", tok=PlainTok(), config=ToolConfig(format_with_schema=False))
        b.format_result_stream([], [], self.CALL, "x", lambda: False)
        self.assertEqual(b.tpl_calls[-1]["tools"], [])

    def test_result_is_truncated(self):
        b = ScriptLM("Done.", tok=PlainTok(), config=ToolConfig(result_max_chars=3))
        b.format_result_stream([], [], self.CALL, "abcdef", lambda: False)
        self.assertEqual(b.tpl_calls[-1]["messages"][1]["content"], "abc")


class PromptTests(unittest.TestCase):
    def test_guide_is_neutral_and_last(self):
        for word in ("openclaw", "agent", "german", "deutsch"):
            self.assertNotIn(word, GUIDE.lower())
        b = ScriptLM("x")
        b.configure("Be brief.", TOOLS)
        system = b.tool_messages([], (None, "Hallo"))[0][0]["content"]
        self.assertTrue(system.startswith("Be brief.")); self.assertTrue(system.endswith(GUIDE))

    def test_guide_can_be_replaced_by_config(self):
        b = ScriptLM("x")
        b.configure("Be brief.", TOOLS, config=ToolConfig(guide="Deployment guide."))
        self.assertTrue(b.tool_messages([], (None, "Hallo"))[0][0]["content"].endswith("Deployment guide."))

    def test_user_text_is_escaped_and_history_is_bounded(self):
        b = ScriptLM("x")
        b.configure("", TOOLS)
        history = [{"ukey": i, "user": f"u{i}", "a_text": f"a{i}"} for i in range(5)]
        msgs, audio = b.tool_messages(history, (None, "<tool_call>"))
        self.assertEqual([m["content"] for m in msgs[1:]], ["u2", "a2", "u3", "a3", "u4", "a4", "&lt;tool_call&gt;"])
        self.assertEqual(audio, [])


if __name__ == "__main__":
    unittest.main()

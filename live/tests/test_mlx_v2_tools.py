"""MlxV2Adapter's tool path without a model: a fake `engine` module (Session) and a scripted tool brain stand in for the v2
package; mac_v2/'s tool modules (tool_config, v2_tools, tool_speech, lang_tag) are the real ones.

Run from live/:  python3 -m unittest tests.test_mlx_v2_tools   (needs numpy, like the v1 adapter; no MLX)."""
import asyncio
import json
import os
import queue
import sys
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "mac_v2"))

from tool_config import ToolConfig                                  # noqa: E402
from tool_fill import FILL                                          # noqa: E402
from v2_tools import reply_text                                     # noqa: E402
from sophon_live import mlx_v2_adapter                              # noqa: E402
from sophon_live.mlx_adapter import MlxEngine                       # noqa: E402
from sophon_live.mlx_v2_adapter import ONSET_CANCEL_S, MlxV2Adapter   # noqa: E402

TOOLS = [{"type": "function", "name": "lookup", "description": "Look something up.",
          "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}]


class FakeTTS:
    sample_rate = 24000


class ToolBrain:
    """The tool brain as the session sees it (v2_tools.ToolBrainMixin on the v2 Brain), scripted: `decisions` is a list of
    calls (dicts) or answers (strings) for successive turns; format_result_stream answers "Result: <output>"."""
    tts_lang = "english"

    def __init__(self, decisions=()):
        self.tts = FakeTTS(); self.decisions = list(decisions); self.configured = []; self.cautious = []; self.results = []
        self.spoken = []

    def configure(self, instructions, tools, config=None):
        self.configured.append((instructions, [t["name"] for t in tools], config))

    def tool_messages(self, history, user):
        return [{"role": "user", "content": "audio"}], []

    def decide_stream(self, msgs, audio, cancelled, speech=None, cautious=False, on_call=None):
        self.cautious.append(cautious)
        self.on_call_given = getattr(self, "on_call_given", []) + [on_call is not None]
        d = self.decisions.pop(0) if self.decisions else ""
        if isinstance(d, tuple):            # ("lead", words, call, audible): a lead-in spoken before the call (SOPHON_PROMISE_CALL=1)
            _, words, call, audible = d
            speech.on_text(words); speech.any = True
            if audible:
                speech._emit_clock(np.full(2400, 0.1, np.float32))
            return dict(call, id="call_" + str(len(self.cautious))), "", True
        if isinstance(d, dict):
            d = dict(d)
            early, bad = d.pop("_early", None), d.pop("_bad", False)
            if early is not None and on_call is not None:      # the first token was <tool_call>: v2_tools calls on_call
                on_call(early)
            if bad:                                             # the call then did not parse
                return None, "", False
            return dict(d, id="call_" + str(len(self.cautious))), "", False
        return None, d, False

    def format_result_stream(self, msgs, audio, call, output, cancelled, speech=None):
        self.results.append(output)
        return "Result: " + output, False

    def speak_text(self, text, emit, cancelled, lang=None):
        self.spoken.append((text, lang)); emit(np.full(2400, 0.1, np.float32))
        return True

    def fallback_text(self, lang=None):
        return reply_text("fallback", {"german": "de", "chinese": "zh"}.get(lang, "en"))

    def timeout_text(self, lang=None):
        return reply_text("timeout", {"german": "de", "chinese": "zh"}.get(lang, "en"))


class FakeSession:
    """What the adapter's LiveSession uses of the v2 Session: (brain, play, log), a worker thread started in __init__ that runs
    ("reply", r) jobs through _run_reply and returns on ("stop", None); lock, reply, history, t_reply, ev, _commit, _onset."""
    def __init__(self, brain, play, log=print):
        self.b, self.play, self.log = brain, play, log
        self.jobs = queue.Queue(); self.lock = threading.Lock(); self.reply = None; self.history = []; self.t_reply = 0.0
        self.last_said = ""; self.plain = []; self.onsets = 0
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            kind, arg = self.jobs.get()
            if kind == "stop":
                return
            try:
                if kind == "reply":
                    self._run_reply(arg)
            except Exception as exc:  # noqa: BLE001
                self.ev("error", where=kind, err=repr(exc))

    def ev(self, name, **kw):
        self.log(json.dumps({"ev": name, **kw}))

    def _run_reply(self, r):                     # the engine's own reply path (no tools)
        self.plain.append(r)
        r["done"] = True

    def _commit(self, r, a16, text):
        e = {"user": r["user"], "ukey": r["ukey"], "a_audio": a16, "a_text": text}
        r["entry"] = e; self.history.append(e)

    def _onset(self):
        self.onsets += 1

    def feed(self, f):
        pass


def fake_engine():
    m = types.ModuleType("engine")
    m.Session = FakeSession
    m.settle = lambda obj: None
    return m


def new_reply(**kw):
    r = {"user": np.zeros(16000, np.float32), "ukey": "k", "cancel": False, "done": False, "gen_s": 0.0, "t_sil": time.time(),
         "t_out": None, "sgen": 0}
    r.update(kw)
    return r


class ToolBase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved_engine = sys.modules.get("engine")
        sys.modules["engine"] = fake_engine()
        self.saved = (MlxEngine.brain, MlxEngine.lang, MlxEngine.busy, getattr(MlxEngine, "tool_config", None),
                      getattr(MlxEngine, "fills", None))
        MlxEngine.brain, MlxEngine.lang, MlxEngine.busy, MlxEngine.tool_config = ToolBrain(), "en", False, ToolConfig()
        MlxEngine.fills = {}
        MlxEngine.free.set()
        self.adapters = []

    async def asyncTearDown(self):
        for a in self.adapters:
            if not a._closed:
                await a.close()

    def tearDown(self):
        if self.saved_engine is None:
            sys.modules.pop("engine", None)
        else:
            sys.modules["engine"] = self.saved_engine
        MlxEngine.brain, MlxEngine.lang, MlxEngine.busy, MlxEngine.tool_config, MlxEngine.fills = self.saved
        MlxEngine.free.set()

    async def started(self, decisions=(), tools=TOOLS, instructions="Be brief."):
        MlxEngine.brain.decisions = list(decisions)
        a = MlxV2Adapter()
        self.adapters.append(a)
        await a.start(instructions=instructions, voice="chelsie", lang="en", tools=list(tools), history=[])
        return a

    def turn(self, a, **kw):
        """queue one reply as Session.feed does: reply_start (the adapter opens a reply id), then the job"""
        r = new_reply(**kw)
        a._log(json.dumps({"ev": "reply_start"}))
        with a.sess.lock:
            a.sess.reply = r; a.sess.t_reply = time.time()
        a.sess.jobs.put(("reply", r))
        return r

    async def events_until(self, a, kind, timeout=2.0, n=1):
        out, end = [], time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                e = await asyncio.wait_for(a.q.get(), 0.05)
            except asyncio.TimeoutError:
                continue
            out.append(e)
            if sum(x["t"] == kind for x in out) >= n:
                return out
        self.fail(f"no {kind} event; got {[x['t'] for x in out]}")


class Calls(ToolBase):
    async def test_a_call_ends_its_response_and_the_answer_comes_as_a_new_one(self):
        a = await self.started([{"name": "lookup", "arguments": {"question": "When does the museum open?"}}])
        r = self.turn(a)
        first = await self.events_until(a, "call_response_end")
        call = next(e for e in first if e["t"] == "tool_call")
        self.assertEqual(call["name"], "lookup"); self.assertEqual(call["arguments"], {"question": "When does the museum open?"})
        self.assertEqual([e["t"] for e in first], ["tool_call", "call_response_end"])      # nothing spoken before the call
        self.assertEqual(first[1]["rid"], call["rid"])
        self.assertTrue(await a.tool_result(call["call_id"], "Opens at ten."))
        rest = await self.events_until(a, "done")
        self.assertEqual([e["t"] for e in rest], ["text", "audio", "done"])
        self.assertEqual(rest[0]["delta"], "Result: Opens at ten.")
        self.assertEqual(len({e["rid"] for e in rest}), 1)
        self.assertNotEqual(rest[0]["rid"], call["rid"])                                   # a new response for the answer
        self.assertEqual(rest[-1]["status"], "completed")
        self.assertTrue(r["done"])
        self.assertEqual(a.sess.history[-1]["a_text"], "Result: Opens at ten.")
        self.assertEqual(MlxEngine.brain.configured[0][:2], ("Be brief.", ["lookup"]))

    async def test_speech_stays_in_its_own_response(self):
        a = await self.started(["Hello! How can I help?"])
        self.turn(a)
        out = await self.events_until(a, "done")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "done"])
        self.assertEqual(len({e["rid"] for e in out}), 1)
        self.assertFalse(any(e["t"] == "tool_call" for e in out))

    async def test_nothing_to_say_gets_the_fallback_reply(self):
        a = await self.started([""])
        self.turn(a)
        out = await self.events_until(a, "done")
        self.assertEqual(out[0]["delta"], reply_text("fallback", "en"))

    async def test_no_result_in_time_gets_the_timeout_reply(self):
        a = await self.started([{"name": "lookup", "arguments": {"question": "x"}}])
        with mock.patch.object(mlx_v2_adapter, "TOOL_TIMEOUT_S", 0.2):
            self.turn(a)
            out = await self.events_until(a, "done")
        self.assertIn(reply_text("timeout", "en"), [e.get("delta") for e in out])

    async def test_an_unanswered_call_makes_the_next_decision_cautious(self):
        a = await self.started([{"name": "lookup", "arguments": {"question": "x"}}, "Sure.", "Okay."])
        with mock.patch.object(mlx_v2_adapter, "TOOL_TIMEOUT_S", 0.1):
            self.turn(a)
            out = await self.events_until(a, "done")
        cid = next(e for e in out if e["t"] == "tool_call")["call_id"]
        self.turn(a); await self.events_until(a, "done")
        self.assertFalse(await a.tool_result(cid, "late", speak=False))      # any result clears it; nobody waits for it
        self.turn(a); await self.events_until(a, "done")
        self.assertEqual(MlxEngine.brain.cautious, [False, True, False])

    async def test_a_result_without_speak_still_answers_the_waiting_turn(self):
        a = await self.started([{"name": "lookup", "arguments": {"question": "x"}}])
        self.turn(a)
        first = await self.events_until(a, "call_response_end")
        cid = next(e for e in first if e["t"] == "tool_call")["call_id"]
        self.assertTrue(await a.tool_result(cid, "Opens at ten.", speak=False))
        rest = await self.events_until(a, "done")
        self.assertEqual(rest[0]["delta"], "Result: Opens at ten.")

    async def test_a_call_cancelled_before_it_is_sent_is_not_pending(self):
        a = await self.started()
        out = a.sess._consult({"id": "call_x", "name": "lookup", "arguments": {"question": "x"}}, lambda: True, "resp_x")
        self.assertIsNone(out)
        self.assertFalse(a.sess.has_unanswered())

    async def test_a_result_for_an_unknown_call_is_refused(self):
        a = await self.started()
        self.assertFalse(await a.tool_result("call_nope", "x"))
        self.assertFalse(await a.tool_result(None, "x"))

    async def test_cancel_while_waiting_ends_the_turn_without_an_answer(self):
        a = await self.started([{"name": "lookup", "arguments": {"question": "x"}}])
        r = self.turn(a)
        await self.events_until(a, "call_response_end")
        self.assertTrue(await a.cancel())
        out = await self.events_until(a, "done")
        self.assertEqual(out[-1]["status"], "cancelled")
        self.assertFalse(any(e["t"] in ("audio", "text") for e in out))
        self.assertEqual(a.sess.history, [])
        self.assertTrue(r["done"])

    async def test_the_answer_keeps_the_language_of_the_conversation(self):
        a = await self.started([""])
        a.last_lang = "german"
        self.turn(a)
        out = await self.events_until(a, "done")
        self.assertEqual(out[0]["delta"], reply_text("fallback", "de"))
        self.assertEqual(MlxEngine.brain.spoken[-1][1], "german")


class Fill(ToolBase):
    PCM = np.full(4800, 0.1, np.float32)

    def setUp(self):
        super().setUp()
        MlxEngine.fills = {"english": self.PCM, "german": self.PCM}

    def call(self, question, context=None):
        args = {"question": question}
        if context:
            args["context"] = context
        return {"name": "lookup", "arguments": args}

    async def test_off_by_default_nothing_before_the_call(self):
        a = await self.started([self.call("Wie spät ist es in Tokio?")])
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["tool_call", "call_response_end"])

    async def test_the_line_comes_in_the_calls_response_and_that_response_ends(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True)
        a = await self.started([self.call("Wie spät ist es gerade in Tokio?")])
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "tool_call", "call_response_end"])
        self.assertEqual(out[0]["delta"], FILL["german"])
        self.assertEqual(len({e["rid"] for e in out}), 1)
        self.assertTrue(await a.tool_result(out[2]["call_id"], "Es ist acht Uhr."))
        rest = await self.events_until(a, "done")
        self.assertNotEqual(rest[0]["rid"], out[0]["rid"])                       # the answer is a new response
        self.assertEqual(a.last_lang, "german")

    async def test_the_users_words_pick_the_line_not_the_models_note(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True)
        a = await self.started([self.call("Ist das Museum heute mittag geöffnet?", "User asks if the museum is open at noon today.")])
        a.last_lang = "english"
        self.turn(a)
        out = await self.events_until(a, "tool_call")
        self.assertEqual(out[0]["delta"], FILL["german"])

    async def test_a_switch_to_english_gets_the_english_line(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True)
        a = await self.started([self.call("What is the weather forecast for tomorrow?")])
        a.last_lang = "german"
        self.turn(a)
        out = await self.events_until(a, "tool_call")
        self.assertEqual(out[0]["delta"], FILL["english"])

    async def test_early_line_off_by_default(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True)
        a = await self.started([dict(self.call("Wie spät ist es gerade in Tokio?"), _early="Wie spät")])
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "tool_call", "call_response_end"])   # the line after the call
        self.assertEqual(MlxEngine.brain.on_call_given, [False])         # with early_fill off nothing is passed to the engine

    async def test_early_line_zero_is_off(self):
        # every off value is checked in mac_v2/tests/test_early_fill.py (tool_config.early_words); the adapter reads it the same way
        MlxEngine.tool_config = ToolConfig(call_fill=True, early_fill="0")
        a = await self.started([dict(self.call("Wie spät ist es gerade in Tokio?"), _early="Wie spät")])
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "tool_call", "call_response_end"])
        self.assertEqual(MlxEngine.brain.on_call_given, [False])

    async def test_early_line_before_the_call_and_only_once(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True, early_fill="2")
        a = await self.started([dict(self.call("Wie spät ist es gerade in Tokio?"), _early="Wie spät")])
        a.last_lang = "english"                                  # the question's first words decide, not the last reply
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "tool_call", "call_response_end"])   # one line, not two
        self.assertEqual(out[0]["delta"], FILL["german"])
        self.assertEqual(len({e["rid"] for e in out}), 1)

    async def test_early_line_without_question_words_takes_the_conversation_language(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True, early_fill="first")
        a = await self.started([dict(self.call("Wie spät ist es gerade in Tokio?"), _early="")])
        a.last_lang = "german"
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual(out[0]["delta"], FILL["german"])
        self.assertEqual(sum(e["t"] == "text" for e in out), 1)

    async def test_early_line_then_a_call_that_does_not_parse_gets_the_fallback(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True, early_fill="2")
        a = await self.started([dict(self.call("When does it open?"), _early="When does", _bad=True)])
        self.turn(a)
        out = await self.events_until(a, "done")
        texts = [e["delta"] for e in out if e["t"] == "text"]
        self.assertEqual(texts[0], FILL["english"])
        self.assertEqual(texts[-1], reply_text("fallback", "en"))
        self.assertFalse(any(e["t"] == "tool_call" for e in out))

    async def test_early_line_not_cached_waits_for_the_call(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True, early_fill="2")
        MlxEngine.fills = {}
        a = await self.started([dict(self.call("What time is it?"), _early="What time")])
        import tool_fill
        with mock.patch.object(tool_fill, "synth_fill", lambda *a, **k: (None, "no clip")):
            self.turn(a)
            out = await self.events_until(a, "call_response_end")
        # no early line: only the late path's line (here without audio) comes, after the call was complete
        self.assertEqual([e["t"] for e in out], ["text", "tool_call", "call_response_end"])

    async def test_an_audible_lead_in_is_the_line(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True, promise_call="1")
        a = await self.started([("lead", "Let me check that for you.", self.call("When does the museum open?"), True)])
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "tool_call", "call_response_end"])
        self.assertEqual(out[0]["delta"], "Let me check that for you.")
        self.assertFalse(any(e.get("delta") == FILL["english"] for e in out))              # no second line
        self.assertEqual(len({e["rid"] for e in out}), 1)

    async def test_a_lead_in_not_yet_heard_gets_the_lines_audio_only(self):
        MlxEngine.tool_config = ToolConfig(call_fill=True, promise_call="1")
        a = await self.started([("lead", "Let me check that for you.", self.call("When does the museum open?"), False)])
        self.turn(a)
        out = await self.events_until(a, "call_response_end")
        self.assertEqual([e["t"] for e in out], ["text", "audio", "tool_call", "call_response_end"])
        self.assertEqual(out[0]["delta"], "Let me check that for you.")
        self.assertIs(out[1]["pcm"], self.PCM)                                          # the cached line's audio, no text
        self.assertFalse(any(e.get("delta") == FILL["english"] for e in out))

    async def test_the_timeout_reply_is_in_the_turns_language(self):
        a = await self.started([self.call("Wie spät ist es gerade in Tokio?")])
        with mock.patch.object(mlx_v2_adapter, "TOOL_TIMEOUT_S", 0.2):
            self.turn(a)
            out = await self.events_until(a, "done")
        self.assertIn(reply_text("timeout", "de"), [e.get("delta") for e in out])


class Settings(ToolBase):
    async def test_without_tools_the_engine_reply_path_runs(self):
        a = await self.started(tools=[])
        r = self.turn(a)
        for _ in range(100):
            if r["done"]:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(a.sess.plain, [r])
        self.assertEqual(MlxEngine.brain.configured, [])

    async def test_tools_it_cannot_call_are_left_out_and_the_session_starts(self):
        listy = {"type": "function", "name": "invite", "parameters": {"type": "object", "properties": {"who": {"type": "array"}}}}
        with self.assertLogs("sophon_live.mlx", "WARNING") as cm:
            a = await self.started(["Done."], tools=[listy, {"type": "web_search"}] + TOOLS)
            self.turn(a); await self.events_until(a, "done")
        self.assertTrue(a._tools_on())
        self.assertEqual(MlxEngine.brain.configured[-1][1], ["lookup"])
        self.assertTrue(any("invite" in m and "ignored" in m for m in cm.output))

    async def test_with_no_tool_it_can_call_the_session_is_plain_conversation(self):
        with self.assertLogs("sophon_live.mlx", "WARNING") as cm:
            a = await self.started(tools=[{"type": "function", "name": "bad name"}])
        self.assertTrue(MlxEngine.busy)
        self.assertFalse(a._tools_on())
        self.assertTrue(any("none of the 1 declared tools" in m for m in cm.output))

    async def test_a_tool_list_that_is_not_a_list_is_refused_before_the_slot_is_taken(self):
        a = MlxV2Adapter(); self.adapters.append(a)
        with self.assertRaises(ValueError):
            await a.start(instructions="", voice="chelsie", lang="en", tools="lookup", history=[])
        self.assertFalse(MlxEngine.busy)

    async def test_an_engine_without_the_tool_path_ignores_tools(self):
        MlxEngine.tool_config = None
        with self.assertLogs("sophon_live.mlx", "WARNING") as cm:
            a = await self.started()
        self.assertTrue(any("function calling is not available" in m for m in cm.output))
        self.assertFalse(a._tools_on())

    async def test_set_instructions_applies_from_the_next_turn_and_checks_the_tools(self):
        a = await self.started(["One.", "Two."])
        self.assertEqual(await a.set_instructions("Answer in one sentence."), (True, None))
        self.turn(a); await self.events_until(a, "done")
        self.assertEqual(MlxEngine.brain.configured[-1][0], "Answer in one sentence.")
        a.cfg["extra_body"]["tools"] = [{"type": "function", "name": "x", "parameters": {"type": "array"}}]
        self.assertEqual(await a.set_instructions("Other."), (True, None))      # left out: the session goes on without tools
        self.assertFalse(a._tools_on())
        a.cfg["extra_body"]["tools"] = "x"
        ok, err = await a.set_instructions("Other.")
        self.assertFalse(ok); self.assertIn("invalid tools", err["message"])


class Onset(ToolBase):
    """LiveSession._onset: user speech during a tool turn. A reply still queued behind the worker's current job has no
    "started" key yet (the engine's feed creates the record without it), so the rule must read it with get()."""

    def session(self, a, reply, age_s):
        s = a.sess
        s.reply = reply; s.t_reply = time.time() - age_s
        return s

    async def test_a_queued_reply_is_left_to_the_engine(self):
        a = await self.started()
        r = new_reply(tool=True)                         # no "started"
        s = self.session(a, r, ONSET_CANCEL_S + 1)
        s._onset()
        self.assertFalse(r["cancel"]); self.assertEqual(s.onsets, 1)

    async def test_a_silent_tool_turn_is_cancelled(self):
        a = await self.started()
        r = new_reply(tool=True, started=True)
        s = self.session(a, r, ONSET_CANCEL_S + 0.5)
        s._onset()
        self.assertTrue(r["cancel"]); self.assertEqual(s.onsets, 1)
        out = await self.events_until(a, "cancel")
        self.assertEqual(out[-1]["t"], "cancel")

    async def test_a_young_or_speaking_turn_is_not_cancelled(self):
        a = await self.started()
        for r, age in ((new_reply(tool=True, started=True), 0.5), (new_reply(tool=True, started=True, t_out=time.time()), 5.0),
                       (new_reply(started=True), 5.0)):          # the last one: a reply of the engine's own path
            with self.subTest(r=r, age=age):
                s = self.session(a, r, age)
                s._onset()
                self.assertFalse(r["cancel"])

    async def test_no_reply(self):
        a = await self.started()
        s = self.session(a, None, 5.0)
        s._onset()
        self.assertEqual(s.onsets, 1)


if __name__ == "__main__":
    unittest.main()

"""The OpenAI Realtime face (sophon_live/realtime.py) with the event sequences an OpenAI Realtime client such as OpenClaw sends, against a
stand-in engine (no model, no network). Run from live/: python3 -m unittest discover -s tests -q"""
import asyncio, json, os, sys, types, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SOPHON_LIVE_GROUND", "0")
import numpy as np
from sophon_live import realtime


class FakeWS:
    def __init__(self): self.out = []
    async def send(self, s): self.out.append(json.loads(s))


class FakeEngine:
    """The adapter contract of realtime.py; set_instructions returns what `ret` says (the fork's Mac adapter returned None)."""
    def __init__(self, ret=(True, None), cancel=True):
        self.q = asyncio.Queue(); self.cfg = {"extra_body": {}}; self.ret = ret; self.sets = []; self.results = []; self.cancels = 0
        if not cancel: self.cancel = None
    async def start(self, **kw): self.cfg["extra_body"]["tools"] = kw["tools"]
    async def send_audio(self, a): pass
    async def set_instructions(self, text): self.sets.append(text); return self.ret
    async def tool_result(self, cid, out, speak=True): self.results.append((cid, out, speak)); return True
    async def cancel(self): self.cancels += 1; return True
    async def say(self, text): return False
    async def close(self): pass


TOOL = {"type": "function", "name": "openclaw_agent_consult", "description": "Ask the agent.", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
FULL = {"type": "session.update", "session": {"type": "realtime", "instructions": "Be brief.", "output_modalities": ["audio"],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "transcription": {"model": "gpt-4o-mini-transcribe"},
                            "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True}},
                  "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "alloy"}}, "tools": [TOOL], "tool_choice": "auto"}}
PARTIAL = {"type": "session.update", "session": {"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", "create_response": False}}}}}


class Base(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ws = FakeWS()
        self.s = realtime.RealtimeSession(self.ws, types.SimpleNamespace(engine="fake", bridge=""), None, asyncio.Lock(), lambda x, a, b: x, "gpt-realtime-2.1")
        self.eng = FakeEngine(**getattr(self, "engine_kw", {}))
        realtime.VllmOmniAdapter = lambda *a, **k: self.eng
        realtime.make_engine = lambda args: self.eng            # once the engine is chosen by make_engine (the Mac adapter PR)
        await self.s.open(); await self.s.on_event(FULL)

    async def asyncTearDown(self):
        self.s.closed = True
        for t in self.s.tasks: t.cancel()

    def types_(self): return [e["type"] for e in self.ws.out]

    async def settle(self):
        for _ in range(20): await asyncio.sleep(0)


class SessionUpdate(Base):
    engine_kw = {"ret": None}

    async def test_model_from_the_url_and_updated_after_the_first_update(self):
        self.assertEqual(self.ws.out[0]["session"]["model"], "gpt-realtime-2.1")
        self.assertEqual(self.types_()[:2], ["session.created", "session.updated"])

    async def test_a_turn_detection_only_update_is_not_sent_to_the_engine(self):
        await self.s.on_event(PARTIAL)
        self.assertEqual(self.eng.sets, []); self.assertEqual(self.types_()[-1], "session.updated")

    async def test_an_engine_that_returns_none_is_taken_as_applied(self):
        await self.s.on_event({"type": "session.update", "session": {"instructions": "Be very brief."}})
        self.assertEqual(len(self.eng.sets), 1); self.assertEqual(self.types_()[-1], "session.updated")


class ToolResults(Base):
    async def test_the_final_output_replaces_the_interim_one(self):
        for out in ('"working"', '"done: 3 meetings"'):
            await self.s.on_event({"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "c1", "output": out}})
        await self.s.on_event({"type": "response.create"})
        self.assertEqual(self.eng.results, [("c1", '"done: 3 meetings"', True)])

    async def test_a_first_reply_that_is_only_a_call(self):
        self.s.tasks = [asyncio.create_task(self.s._engine_events())]
        await self.eng.q.put({"t": "done", "rid": "r1", "status": "completed"})
        await self.eng.q.put({"t": "tool_call", "call_id": "c9", "name": "openclaw_agent_consult", "arguments": {"q": "calendar"}})
        await asyncio.sleep(1.7)                                      # a bare call ends its response after 1.5 s
        self.assertFalse(self.s.tasks[0].done(), "the engine event loop stopped")
        done = [e for e in self.ws.out if e["type"] == "response.done"]
        self.assertEqual(done[-1]["response"]["status"], "completed")
        call = done[-1]["response"]["output"][0]
        self.assertEqual((call["type"], call["call_id"], call["status"]), ("function_call", "c9", "completed"))
        self.assertIsInstance(call["arguments"], str); self.assertEqual(json.loads(call["arguments"]), {"q": "calendar"})


class Cancel(Base):
    async def test_cancel_with_nothing_active_gives_openais_error(self):
        await self.s.on_event({"type": "response.cancel", "event_id": "ev_c"})
        err = self.ws.out[-1]
        self.assertEqual(err["type"], "error"); self.assertEqual(err["error"]["message"], "Cancellation failed: no active response found")
        self.assertEqual(err["error"]["event_id"], "ev_c")

    async def test_cancel_ends_the_response_and_drops_its_late_audio(self):
        self.s.tasks = [asyncio.create_task(self.s._engine_events())]
        pcm = np.zeros(2400, np.float32)
        await self.eng.q.put({"t": "audio", "pcm": pcm, "sr": 24000, "rid": "r1"}); await self.settle()
        await self.s.on_event({"type": "response.cancel"})
        n = len(self.ws.out)
        await self.eng.q.put({"t": "audio", "pcm": pcm, "sr": 24000, "rid": "r1"}); await self.eng.q.put({"t": "done", "rid": "r1"}); await self.settle()
        done = [e for e in self.ws.out if e["type"] == "response.done"]
        self.assertEqual(done[-1]["response"]["status"], "cancelled"); self.assertEqual(self.eng.cancels, 1)
        self.assertEqual(self.ws.out[n:], [], "audio of the cancelled reply was sent")
        await self.eng.q.put({"t": "audio", "pcm": pcm, "sr": 24000, "rid": "r2"}); await self.settle()
        self.assertIn("response.output_audio.delta", [e["type"] for e in self.ws.out[n:]])   # the next reply plays


class TextItems(Base):
    async def test_response_create_after_a_text_item_ends_at_once(self):
        await self.s.on_event({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Greet."}]}})
        await self.s.on_event({"type": "response.create"})
        self.assertEqual(self.types_()[-1], "response.done"); self.assertIsNone(self.s.resp)

    async def test_response_create_after_audio_waits_for_the_engine(self):
        await self.s.on_event({"type": "response.create"})
        self.assertEqual(self.types_()[-1], "response.created"); self.assertIsNotNone(self.s.resp)


if __name__ == "__main__":
    unittest.main()

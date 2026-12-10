"""call_response_end: the adapter's signal that nothing more will be said in the engine reply that carried a function call, so realtime.py
ends that response at once instead of after its no_audio_wait (NO_AUDIO_WAIT_S, 1.5 s; patched short here); without the signal the wait
stays as it was. Gateway only, with a stand-in engine (no model, no network); the Mac adapter's side is in test_mac_adapter_call_end.py.
Run from live/: python3 -m unittest discover -s tests -q"""
import asyncio, json, os, sys, time, types, unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SOPHON_LIVE_GROUND", "0")
import numpy as np
from sophon_live import realtime

WAIT = 0.05                                                     # NO_AUDIO_WAIT_S in these tests


async def until(pred, timeout=1.0, step=0.005):
    """Poll pred() on the event loop until it is true or the timeout passes; returns its last value."""
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() >= end:
            return pred()
        await asyncio.sleep(step)
    return True


class FakeWS:
    def __init__(self): self.out = []
    async def send(self, s): self.out.append(json.loads(s))


class FakeEngine:
    """The adapter contract of realtime.py, with no model behind it."""
    def __init__(self):
        self.q = asyncio.Queue(); self.cfg = {"extra_body": {}}; self.results = []; self.cancels = 0; self.closed = False
    async def start(self, **kw): self.cfg["extra_body"]["tools"] = kw["tools"]
    async def send_audio(self, a): pass
    async def set_instructions(self, text): return True, None
    async def tool_result(self, cid, out, speak=True): self.results.append((cid, out, speak)); return True
    async def cancel(self): self.cancels += 1; return True
    async def say(self, text): return False
    async def close(self): self.closed = True


TOOL = {"type": "function", "name": "openclaw_agent_consult", "description": "Ask the agent.", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
FULL = {"type": "session.update", "session": {"type": "realtime", "instructions": "Be brief.", "output_modalities": ["audio"],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "transcription": {"model": "gpt-4o-mini-transcribe"},
                            "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True}},
                  "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "alloy"}}, "tools": [TOOL], "tool_choice": "auto"}}
PCM = np.zeros(2400, np.float32)


def call(rid, cid="c1"): return {"t": "tool_call", "call_id": cid, "name": "openclaw_agent_consult", "arguments": {"q": "calendar"}, "rid": rid}
def end(rid): return {"t": "call_response_end", "rid": rid}
def audio(rid): return {"t": "audio", "pcm": PCM, "sr": 24000, "rid": rid}
def done(rid): return {"t": "done", "rid": rid, "status": "completed"}


class Base(unittest.IsolatedAsyncioTestCase):
    wait = WAIT

    async def asyncSetUp(self):
        self.ws = FakeWS()
        self.eng = FakeEngine()
        for attr, value in (("make_engine", lambda args: self.eng), ("NO_AUDIO_WAIT_S", self.wait)):
            p = mock.patch.object(realtime, attr, value); p.start(); self.addCleanup(p.stop)
        self.s = realtime.RealtimeSession(self.ws, types.SimpleNamespace(engine="fake", bridge=""), None, asyncio.Lock(), lambda x, a, b: x, "gpt-realtime-2.1")
        await self.s.open(); await self.s.on_event(FULL)        # starts the session's own engine event loop on self.eng.q

    async def asyncTearDown(self):
        self.s.closed = True
        for t in self.s.tasks: t.cancel()

    def types_(self): return [e["type"] for e in self.ws.out]
    def dones(self): return [e["response"] for e in self.ws.out if e["type"] == "response.done"]
    def deltas(self): return [e for e in self.ws.out if e["type"] == "response.output_audio.delta"]

    async def put(self, *evs):
        """Hand engine events to the session and return once it has taken them all."""
        for e in evs: await self.eng.q.put(e)
        await until(self.eng.q.empty)
        await asyncio.sleep(0)                                  # the session finishes the last event before it waits for the next

    async def ends_after_the_wait(self, t0):
        self.assertEqual(self.dones(), [], "the call response ended before the wait")
        self.assertTrue(await until(lambda: len(self.dones()) == 1), "the call response never ended")
        self.assertGreaterEqual(time.monotonic() - t0, WAIT * 0.8)   # asyncio may fire a timer up to its clock resolution early
        self.assertEqual(self.dones()[0]["status"], "completed")


class Signal(Base):
    wait = 30.0                                                 # only the signal can end the response here

    async def test_signal_ends_the_call_response_right_after_the_arguments(self):
        await self.put(call("r1"), end("r1"))
        t = self.types_(); i = t.index("response.function_call_arguments.done")
        self.assertEqual(t[i + 1:], ["response.output_item.done", "conversation.item.done", "response.done"])
        d = self.dones()[0]
        self.assertEqual(d["status"], "completed")
        self.assertEqual([(o["type"], o["call_id"]) for o in d["output"]], [("function_call", "c1")])
        self.assertIsNone(self.s.resp); self.assertEqual(self.s.call_resp, {})
        await asyncio.sleep(WAIT * 3)
        self.assertEqual(len(self.dones()), 1)                  # nothing else ends it a second time

    async def test_a_repeated_signal_is_ignored(self):
        await self.put(call("r1"), end("r1"), end("r1"))
        self.assertEqual(len(self.dones()), 1)


class Fallback(Base):
    async def test_no_signal_keeps_the_wait(self):
        t0 = time.monotonic()
        await self.put(call("r1"))
        await self.ends_after_the_wait(t0)
        self.assertEqual(self.s.call_resp, {})

    async def test_a_call_without_a_reply_id_keeps_the_wait(self):     # the vLLM-Omni / CUDA adapter's tool_call shape
        t0 = time.monotonic()
        await self.put({"t": "tool_call", "call_id": "c1", "name": "openclaw_agent_consult", "arguments": {"q": "calendar"}})
        self.assertEqual(self.s.call_resp, {})
        await self.ends_after_the_wait(t0)


class Stale(Base):
    async def test_a_signal_for_another_reply_is_ignored(self):
        await self.put(call("r1"), end("r0"), end(None))
        self.assertEqual(self.dones(), [])
        self.assertTrue(await until(lambda: len(self.dones()) == 1))   # the fallback still ends it
        await asyncio.sleep(WAIT * 3)
        self.assertEqual(len(self.dones()), 1)

    async def test_a_signal_after_the_fallback_is_ignored(self):
        await self.put(call("r1"))
        self.assertTrue(await until(lambda: len(self.dones()) == 1))
        await self.put(end("r1"))
        self.assertEqual(len(self.dones()), 1); self.assertNotIn("r1", self.s.ended)


class AudioAfterSignal(Base):
    async def test_audio_with_the_same_reply_id_opens_the_next_response(self):
        await self.put(call("r1"), end("r1"))
        first = self.dones()[0]["id"]
        await self.put(audio("r1"))
        deltas = self.deltas()
        self.assertTrue(deltas)
        self.assertNotIn(first, {e["response_id"] for e in deltas})
        await self.put(done("r1"))                              # now the end of the reply that speaks
        ids = [d["id"] for d in self.dones()]
        self.assertEqual(ids.count(first), 1); self.assertEqual(ids[-1], deltas[0]["response_id"])
        self.assertIsNone(self.s.resp)

    async def test_the_engines_own_end_of_the_call_reply_does_not_end_the_next_one(self):
        await self.put(call("r1"), end("r1"), audio("r2"))
        nxt = self.s.resp
        self.assertIsNotNone(nxt)
        await self.put(done("r1"))
        self.assertFalse(nxt["done"], "a late done of the call reply ended the reply that is playing")
        await self.put(done("r2"))
        self.assertTrue(nxt["done"]); self.assertEqual(len(self.dones()), 2)
        self.assertNotIn(self.dones()[0]["id"], {e["response_id"] for e in self.deltas()})


class CancelAndClose(Base):
    async def test_cancel_while_waiting_then_a_late_signal(self):
        await self.put(call("r1"))
        await self.s.on_event({"type": "response.cancel"})
        await self.put(end("r1"))
        await asyncio.sleep(WAIT * 3)
        d = self.dones()
        self.assertEqual(len(d), 1); self.assertEqual(d[0]["status"], "cancelled"); self.assertEqual(self.eng.cancels, 1)
        self.assertEqual(self.s.call_resp, {}); self.assertNotIn("r1", self.s.ended)

    async def test_disconnect_while_waiting(self):
        await self.put(call("r1"))
        n = len(self.ws.out)
        await self.s.close()
        await self.eng.q.put(end("r1")); await asyncio.sleep(WAIT * 3)
        self.assertEqual(self.ws.out[n:], [], "an event was sent after the client went away")
        self.assertTrue(self.eng.closed)

    async def test_close_cancels_the_empty_response_timer(self):
        await self.s.on_event({"type": "response.create"})      # an open response that waits up to 12 s for the engine to speak
        h = self.s.resp["empty_timer"]
        n = len(self.ws.out)
        await self.s.close()
        self.assertTrue(h.cancelled(), "the 12 s timer would still end the response after the client went away")
        self.assertEqual(self.ws.out[n:], [])


if __name__ == "__main__":
    unittest.main()

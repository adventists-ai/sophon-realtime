"""The Mac adapter's side of call_response_end: in the call-first tool style MlxAdapter sends it right after a call in a reply that has
not spoken, with the call's reply id; in the lead-in style it sends nothing and the gateway keeps its 1.5 s wait. MlxAdapter without a
model (no MLX, no network). Run from live/: python3 -m unittest discover -s tests -q"""
import asyncio, json, os, sys, time, types, unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SOPHON_LIVE_GROUND", "0")
import numpy as np
from sophon_live import realtime, mlx_adapter

CALL = {"id": "c1", "name": "openclaw_agent_consult", "arguments": {"q": "calendar"}}
STYLE_VARS = ("SOPHON_LIVE_CALL_END", "SOPHON_TOOL_STYLE")


async def until(pred, timeout=1.0, step=0.005):
    """Poll pred() on the event loop until it is true or the timeout passes; returns its last value."""
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() >= end:
            return pred()
        await asyncio.sleep(step)
    return True


def adapter(loop):
    a = mlx_adapter.MlxAdapter(); a.loop = loop; a.sess = types.SimpleNamespace()
    return a


class MacAdapter(unittest.IsolatedAsyncioTestCase):
    async def drain(self, a):
        await asyncio.sleep(0.01)                               # _put hands events over with call_soon_threadsafe: all are scheduled by now
        out = []
        while not a.q.empty(): out.append(a.q.get_nowait())
        return out

    async def emit(self, a, env):
        """One reply that only calls a tool, as the engine's worker reports it, with exactly these style variables set."""
        with mock.patch.dict(os.environ):
            for k in STYLE_VARS: os.environ.pop(k, None)
            os.environ.update(env)
            a._log(json.dumps({"ev": "reply_start"})); a._on_tool_call(CALL)
        return [e["t"] for e in await self.drain(a)]

    async def test_call_first_sends_the_end_with_the_calls_reply_id(self):
        a = adapter(asyncio.get_running_loop())
        with mock.patch.dict(os.environ):
            for k in STYLE_VARS: os.environ.pop(k, None)        # default style: call first
            a._log(json.dumps({"ev": "reply_start"})); a._on_tool_call(CALL)
        ev = await self.drain(a)
        self.assertEqual([e["t"] for e in ev], ["tool_call", "call_response_end"])
        self.assertEqual(ev[0]["call_id"], "c1")
        self.assertEqual(ev[0]["rid"], ev[1]["rid"]); self.assertTrue(ev[0]["rid"].startswith("resp_"))

    async def test_lead_in_style_sends_no_end_and_the_call_carries_its_replys_id(self):
        a = adapter(asyncio.get_running_loop())
        with mock.patch.dict(os.environ):
            os.environ.pop("SOPHON_LIVE_CALL_END", None); os.environ["SOPHON_TOOL_STYLE"] = "leadin"   # mac/tools.py lead-in wording
            a._log(json.dumps({"ev": "reply_start"})); a._play(np.zeros(480, np.float32)); a._on_tool_call(CALL)
        ev = await self.drain(a)
        self.assertEqual([e["t"] for e in ev], ["audio", "tool_call"])
        self.assertEqual(ev[0]["rid"], ev[1]["rid"])

    async def test_default_style_is_call_first_and_sends_the_end(self):
        # mac/tools.py: SOPHON_TOOL_STYLE unset means "first" (call before any words)
        loop = asyncio.get_running_loop()
        self.assertEqual(await self.emit(adapter(loop), {}), ["tool_call", "call_response_end"])
        self.assertEqual(await self.emit(adapter(loop), {"SOPHON_TOOL_STYLE": "leadin"}), ["tool_call"])

    async def test_call_end_env_forces_on_and_off(self):
        loop = asyncio.get_running_loop()
        self.assertEqual(await self.emit(adapter(loop), {"SOPHON_LIVE_CALL_END": "1", "SOPHON_TOOL_STYLE": "leadin"}), ["tool_call", "call_response_end"])
        self.assertEqual(await self.emit(adapter(loop), {"SOPHON_LIVE_CALL_END": "0", "SOPHON_TOOL_STYLE": "first"}), ["tool_call"])

    async def test_a_reply_that_has_spoken_gets_no_end(self):
        a = adapter(asyncio.get_running_loop())
        with mock.patch.dict(os.environ):
            for k in STYLE_VARS: os.environ.pop(k, None)
            a._log(json.dumps({"ev": "reply_start"})); a._play(np.zeros(480, np.float32)); a._on_tool_call(CALL)
        self.assertEqual([e["t"] for e in await self.drain(a)], ["audio", "tool_call"])


class FakeWS:
    def __init__(self): self.out = []
    async def send(self, s): self.out.append(json.loads(s))


class FakeEngine:
    def __init__(self): self.q = asyncio.Queue(); self.cfg = {"extra_body": {}}
    async def start(self, **kw): self.cfg["extra_body"]["tools"] = kw["tools"]
    async def send_audio(self, a): pass
    async def set_instructions(self, text): return True, None
    async def tool_result(self, cid, out, speak=True): return True
    async def cancel(self): return True
    async def say(self, text): return False
    async def close(self): pass


TOOL = {"type": "function", "name": "openclaw_agent_consult", "description": "Ask the agent.", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
FULL = {"type": "session.update", "session": {"type": "realtime", "instructions": "Be brief.", "output_modalities": ["audio"],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad"}},
                  "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "alloy"}}, "tools": [TOOL], "tool_choice": "auto"}}


class MacAdapterThroughTheGateway(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ws = FakeWS(); self.eng = FakeEngine()
        p = mock.patch.object(realtime, "make_engine", lambda args: self.eng); p.start(); self.addCleanup(p.stop)
        self.s = realtime.RealtimeSession(self.ws, types.SimpleNamespace(engine="fake", bridge=""), None, asyncio.Lock(), lambda x, a, b: x, "gpt-realtime-2.1")
        await self.s.open(); await self.s.on_event(FULL)

    async def asyncTearDown(self):
        self.s.closed = True
        for t in self.s.tasks: t.cancel()

    async def test_a_call_first_reply_ends_its_response_at_once(self):
        a = adapter(asyncio.get_running_loop()); a.q = self.eng.q
        with mock.patch.dict(os.environ):
            for k in STYLE_VARS: os.environ.pop(k, None)
            a._log(json.dumps({"ev": "reply_start"})); a._on_tool_call(CALL)
        # well inside the real 1.5 s fallback (not patched here), so only the signal can have ended it
        self.assertTrue(await until(lambda: any(e["type"] == "response.done" for e in self.ws.out), timeout=0.5))
        self.assertEqual(self.ws.out[-1]["type"], "response.done")
        self.assertEqual(self.ws.out[-1]["response"]["output"][0]["call_id"], "c1")


if __name__ == "__main__":
    unittest.main()

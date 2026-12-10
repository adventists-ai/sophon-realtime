"""The engine slot across sessions (close, a refused second session, reopen) with a stand-in for the Mac engine's one-conversation
rule: a session's close() must give the slot back however it is reached. No model, no network.
Run from live/: python3 -m unittest discover -s tests -q"""
import asyncio, json, os, sys, threading, time, types, unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SOPHON_LIVE_GROUND", "0")
import numpy as np
import websockets
from sophon_live import realtime

CLOSED = websockets.ConnectionClosed.__new__(websockets.ConnectionClosed)   # its constructor differs between websockets versions


async def until(pred, timeout=1.0, step=0.005):
    """Poll pred() on the event loop until it is true or the timeout passes; returns its last value."""
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() >= end:
            return pred()
        await asyncio.sleep(step)
    return True


class FakeWS:
    def __init__(self): self.out = []; self.dead = False
    async def send(self, s):
        if self.dead: raise CLOSED                               # the client has gone
        self.out.append(json.loads(s))


class SlotEngine:
    """MlxAdapter's slot rule: one conversation at a time; close() waits for the worker to stop, then gives the slot back."""
    busy = False

    def __init__(self): self.q = asyncio.Queue(); self.cfg = {"extra_body": {}}; self.owns = False; self.closes = 0
    async def start(self, **kw):
        if SlotEngine.busy: raise RuntimeError("the Mac engine holds one conversation at a time")
        SlotEngine.busy = self.owns = True; self.cfg["extra_body"]["tools"] = kw["tools"]
    async def send_audio(self, a): pass
    async def set_instructions(self, text): return True, None
    async def tool_result(self, cid, out, speak=True): return True
    async def cancel(self): return True
    async def say(self, text): return False
    async def close(self):
        self.closes += 1
        await asyncio.sleep(0.05)                                # the worker stopping (MlxAdapter.close waits for it in a thread)
        if self.owns: SlotEngine.busy = self.owns = False


FULL = {"type": "session.update", "session": {"type": "realtime", "instructions": "Be brief.", "output_modalities": ["audio"],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad"}},
                  "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "alloy"}}}}
PCM = np.zeros(2400, np.float32)


class Slot(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        SlotEngine.busy = False; self.sessions = []
        p = mock.patch.object(realtime, "make_engine", lambda args: SlotEngine()); p.start(); self.addCleanup(p.stop)

    async def asyncTearDown(self):
        for s in self.sessions:
            s.closed = True
            for t in s.tasks: t.cancel()

    def session(self):
        s = realtime.RealtimeSession(FakeWS(), types.SimpleNamespace(engine="fake", bridge=""), None, asyncio.Lock(), lambda x, a, b: x, "gpt-realtime-2.1")
        self.sessions.append(s); return s

    async def start(self, s):
        """session.updated when the session got the engine, error when it was refused."""
        await s.open(); await s.on_event(FULL)
        return s.ws.out[-1]["type"]

    async def put(self, s, e):
        """Hand one engine event to session s and return once it has taken it."""
        await s.engine.q.put(e)
        await until(s.engine.q.empty)
        await asyncio.sleep(0)                                  # the session finishes the event before it waits for the next

    async def test_close_refuse_reopen(self):                    # a reply that has ended before the first session closes
        a, b = self.session(), self.session()
        self.assertEqual(await self.start(a), "session.updated")
        await self.put(a, {"t": "audio", "pcm": PCM, "sr": 24000, "rid": "r1"})
        self.assertEqual(await self.start(b), "error")
        await self.put(a, {"t": "done", "rid": "r1", "status": "completed"})
        await a.close(); await b.close()
        self.assertEqual(await self.start(self.session()), "session.updated")

    async def test_a_send_after_the_client_left_does_not_keep_the_slot(self):
        a = self.session()
        self.assertEqual(await self.start(a), "session.updated")
        a.ws.dead = True
        await a.engine.q.put({"t": "audio", "pcm": PCM, "sr": 24000, "rid": "r1"})
        self.assertTrue(await until(lambda: a.closed), "send() did not see the dead socket")
        await a.close()                                         # before the fix: returned at once, the engine was never closed
        self.assertEqual(a.engine.closes, 1); self.assertFalse(SlotEngine.busy)
        self.assertEqual(await self.start(self.session()), "session.updated")

    async def test_an_engine_error_that_closes_the_session_releases_the_slot(self):
        a = self.session()
        self.assertEqual(await self.start(a), "session.updated")
        await a.engine.q.put({"t": "error", "message": "engine connection closed"})
        self.assertTrue(await until(lambda: not SlotEngine.busy))   # before the fix: close() cancelled its own task inside engine.close()
        self.assertEqual(await self.start(self.session()), "session.updated")

    async def test_a_cancelled_close_still_releases_the_slot(self):
        a = self.session()
        self.assertEqual(await self.start(a), "session.updated")
        t = asyncio.create_task(a.close()); await asyncio.sleep(0.01); t.cancel()   # cancelled while engine.close() is still running
        await asyncio.gather(t, return_exceptions=True)
        self.assertTrue(await until(lambda: not SlotEngine.busy))
        self.assertEqual(await self.start(self.session()), "session.updated")


    async def test_a_failed_engine_close_is_logged_even_when_the_caller_was_cancelled(self):
        a = self.session()
        self.assertEqual(await self.start(a), "session.updated")
        async def failing_close():
            await asyncio.sleep(0.05); raise RuntimeError("worker gone")
        a.engine.close = failing_close
        with self.assertLogs("sophon_live.realtime", "WARNING") as logs:
            t = asyncio.create_task(a.close()); await asyncio.sleep(0.01); t.cancel()
            await asyncio.gather(t, return_exceptions=True)
            await asyncio.sleep(0.1)
        self.assertTrue(any("engine close failed" in m for m in logs.output), logs.output)

if __name__ == "__main__":
    unittest.main()

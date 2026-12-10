"""MlxAdapter (live/sophon_live/mlx_adapter.py) against a stand-in for the Mac engine: no MLX or weights needed.
Run from the repository root: python3 -m unittest discover -s mac/tests -q"""
import asyncio, concurrent.futures, importlib.util, json, os, sys, threading, types, unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import numpy as np
except ImportError as exc:
    np = None; SKIP = str(exc)


class FakeBrain:
    def __init__(self):
        self.ex = concurrent.futures.ThreadPoolExecutor(max_workers=1); self.instructions = None; self.tools = None; self.applied_on = None

    def submit(self, fn, *a): return self.ex.submit(fn, *a)

    def set_instructions(self, t): self.instructions = t; self.applied_on = threading.current_thread()

    def set_tools(self, t): self.tools = t


class FakeSession:
    last = None

    def __init__(self, brain, play, log=print, tools=None, on_tool_call=None, on_text=None, tool_timeout=None, **kw):
        FakeSession.last = self; self.play = play; self.log = log; self.on_tool_call = on_tool_call; self.tool_timeout = tool_timeout
        self.frames = []; self.results = []; self.interrupted = 0; self.stopped = threading.Event()

    def feed(self, f): self.frames.append(len(f))

    def tool_result(self, cid, out, speak=True): self.results.append((cid, out, speak)); return True

    def interrupt(self): self.interrupted += 1; return self.interrupted == 1

    def close(self): self.stopped.set()


def load_adapter():
    sys.modules["engine"] = types.SimpleNamespace(Session=FakeSession, Brain=None, raise_qos=lambda: None)
    spec = importlib.util.spec_from_file_location("mlx_adapter_under_test", os.path.join(ROOT, "live", "sophon_live", "mlx_adapter.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@unittest.skipIf(np is None, "needs numpy")
class MlxAdapterTest(unittest.TestCase):
    def setUp(self):
        self.m = load_adapter(); self.m.MlxEngine.brain = FakeBrain(); self.m.MlxEngine.lang = "en"; self.m.MlxEngine.busy = False

    def run_(self, coro): return asyncio.run(coro)

    def started(self):
        a = self.m.MlxAdapter()

        async def go():
            await a.start(instructions="hi", voice="alloy", lang="en", tools=[{"type": "function", "name": "t"}], history=[])
        self.run_(go()); return a

    def test_set_instructions_returns_ok_and_error_like_the_vllm_adapter(self):
        a = self.started()

        async def go():
            ok, err = await a.set_instructions("new")         # realtime.py unpacks this result: None would raise TypeError
            return ok, err
        self.assertEqual(self.run_(go()), (True, None))
        self.m.MlxEngine.brain.ex.submit(lambda: None).result()
        self.assertEqual(self.m.MlxEngine.brain.instructions, "new")
        self.assertTrue(self.m.MlxEngine.brain.applied_on.name.startswith("ThreadPoolExecutor"))   # on the model thread, not the event loop

    def test_say_is_reported_as_unsupported(self):
        a = self.started()
        self.assertIs(self.run_(a.say("hello")), False)

    def test_cancel_goes_to_the_session(self):
        a = self.started()
        self.assertTrue(self.run_(a.cancel())); self.assertFalse(self.run_(a.cancel()))

    def test_tool_timeout_is_long_enough_for_an_agent_consult(self):
        self.started()
        self.assertGreaterEqual(FakeSession.last.tool_timeout, 60)

    def test_audio_is_fed_in_20_ms_frames(self):
        a = self.started()
        self.run_(a.send_audio(np.zeros(1000, np.float32)))
        self.assertEqual(FakeSession.last.frames, [320, 320, 320])

    def test_one_conversation_at_a_time(self):
        self.started()
        b = self.m.MlxAdapter()
        with mock.patch.dict(os.environ, {"SOPHON_LIVE_SLOT_WAIT_S": "0"}), self.assertRaises(RuntimeError):   # refused without sitting out the slot wait
            self.run_(b.start(instructions="", voice="alloy", lang="en", tools=[], history=[]))

    def test_tool_call_and_reply_events(self):
        a = self.m.MlxAdapter()

        async def go():
            await a.start(instructions="", voice="alloy", lang="en", tools=[], history=[])
            s = FakeSession.last
            s.log(json.dumps({"ev": "reply_start"})); s.play(np.zeros(240, np.float32)); s.on_tool_call({"id": "c1", "name": "t", "arguments": {}})
            s.log(json.dumps({"ev": "reply_done", "cancelled": False})); s.play(None)
            await asyncio.sleep(0.05)
            out = []
            while not a.q.empty(): out.append(a.q.get_nowait())
            return out
        ev = self.run_(go())
        self.assertEqual([e["t"] for e in ev], ["audio", "tool_call", "done", "cancel"])
        self.assertEqual(ev[0]["rid"], ev[2]["rid"]); self.assertEqual(ev[0]["sr"], 24000)


if __name__ == "__main__":
    unittest.main()

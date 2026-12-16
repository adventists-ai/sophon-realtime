"""The GPT-Live face (/v1/live/sessions, gateway.LiveSession) on the Mac adapters. LiveSession gives every engine the same calls
(start with tts_lang and turn_mode, send_audio with an optional camera frame, commit, clear_input, tool_result with final and say);
MlxAdapter and MlxV2Adapter must accept them. A stand-in replaces the engine's Session: no model, no network.
Run from live/: python3 -m unittest discover -s tests -q"""
import asyncio, base64, inspect, json, os, sys, threading, types, unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SOPHON_LIVE_GROUND", "0")
import numpy as np
from sophon_live import adapters, gateway, mlx_adapter, mlx_v2_adapter

METHODS = ("start", "send_audio", "commit", "clear_input", "cancel", "set_instructions", "say", "tool_result", "close")
MAC = (mlx_adapter.MlxAdapter, mlx_v2_adapter.MlxV2Adapter)


class Signatures(unittest.TestCase):
    def test_the_mac_adapters_take_every_argument_the_engine_adapters_take(self):
        for ref in (adapters.VllmOmniAdapter, adapters.V2Adapter):
            for name in METHODS:
                want = inspect.signature(getattr(ref, name)).parameters
                for cls in MAC:
                    with self.subTest(method=name, adapter=cls.__name__, like=ref.__name__):
                        self.assertTrue(hasattr(cls, name), f"{cls.__name__} has no {name}()")
                        have = inspect.signature(getattr(cls, name)).parameters
                        if any(p.kind is p.VAR_KEYWORD for p in have.values()):
                            continue
                        missing = [k for k, p in want.items() if k not in have and p.kind is not p.VAR_KEYWORD]
                        self.assertEqual(missing, [])


class FakeSession:
    """The engine Session as the adapters use it here: audio frames in, a tool result in, a worker that has already stopped."""
    def __init__(self, *a, **kw):
        self.stopped = threading.Event(); self.stopped.set(); self.fed = []; self.results = []

    def feed(self, f): self.fed.append(f)
    def tool_result(self, call_id, output, speak=True): self.results.append((call_id, output, speak)); return True
    def interrupt(self): return True
    def close(self): pass


class FakeWS:
    def __init__(self): self.sent = []
    async def send(self, s): self.sent.append(json.loads(s))
    async def close(self): pass


class LiveFace(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        E = mlx_adapter.MlxEngine
        for attr, value in (("brain", types.SimpleNamespace(set_instructions=lambda text: None)), ("lang", "en"), ("busy", False),
                            ("free", threading.Event())):
            p = mock.patch.object(E, attr, value); p.start(); self.addCleanup(p.stop)
        eng = types.ModuleType("engine"); eng.Session = FakeSession
        prev = sys.modules.get("engine"); sys.modules["engine"] = eng
        self.addCleanup(lambda: sys.modules.__setitem__("engine", prev) if prev is not None else sys.modules.pop("engine", None))
        p = mock.patch.dict(os.environ, {"SOPHON_LIVE_LANG": "en"}); p.start(); self.addCleanup(p.stop)
        self.ws = FakeWS()
        args = types.SimpleNamespace(engine="mlx", bridge="http://127.0.0.1:8098")
        self.s = gateway.LiveSession(self.ws, args, None, asyncio.Lock())
        self.addAsyncCleanup(self.s.close, "test over")

    async def start(self, **session):
        with mock.patch.object(gateway, "make_engine", lambda a: mlx_adapter.MlxAdapter()):
            await self.s.on_event({"type": "session.start", "session": dict({"instructions": "Be brief."}, **session)})
        return [e["type"] for e in self.ws.sent]

    async def test_a_live_session_starts_on_the_mac_engine(self):
        types_ = await self.start()
        self.assertEqual(types_, ["session.started"], self.ws.sent)
        self.assertTrue(self.s.started)

    async def test_audio_reaches_the_engine_with_and_without_a_camera_frame(self):
        await self.start()
        pcm = base64.b64encode((np.ones(3200) * 1000).astype("<i2").tobytes()).decode()
        await self.s.on_event({"type": "session.input_audio.append", "audio": pcm})
        self.s.frame = "aGVsbG8="                                  # a camera frame waiting for the next audio
        await self.s.on_event({"type": "session.input_audio.append", "audio": pcm})
        self.assertGreaterEqual(sum(len(f) for f in self.s.engine.sess.fed), 3200)
        self.assertNotIn("error", [e["type"] for e in self.ws.sent])

    async def test_client_turn_events_are_accepted(self):
        await self.start(turn_detection={"type": "client"})
        for t in ("session.input_audio.commit", "session.input_audio.clear", "session.response.cancel"):
            await self.s.on_event({"type": t})
        self.assertNotIn("error", [e["type"] for e in self.ws.sent])

    async def test_a_tool_result_with_final_and_say_reaches_the_engine(self):
        await self.start()
        for kw in ({"final": False}, {"final": True, "say": "It is sunny."}):
            self.assertTrue(await self.s.engine.tool_result("c1", "sunny", speak=True, **kw))
        self.assertEqual(self.s.engine.sess.results, [("c1", "sunny", True)] * 2)


class V2Start(unittest.IsolatedAsyncioTestCase):
    async def test_the_v2_adapter_takes_the_live_faces_start_arguments(self):
        E = mlx_adapter.MlxEngine
        for attr, value in (("brain", types.SimpleNamespace()), ("lang", "en"), ("busy", False), ("free", threading.Event())):
            p = mock.patch.object(E, attr, value); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(mlx_v2_adapter, "_live_session_class", lambda: FakeSession); p.start(); self.addCleanup(p.stop)
        a = mlx_v2_adapter.MlxV2Adapter()
        await a.start(instructions="", voice="chelsie", lang="en", tools=[], history=[], tts_lang="en", turn_mode="")
        self.assertTrue(a._owns)
        await a.send_audio(np.zeros(1600, np.float32), None)
        await a.commit(); await a.clear_input()
        await a.close()


if __name__ == "__main__":
    unittest.main()

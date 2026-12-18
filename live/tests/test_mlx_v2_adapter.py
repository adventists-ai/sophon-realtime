"""MlxV2Adapter without a model: a fake `engine` module stands in for the v2 package (Brain, Session, settle).

Run from live/:  python3 -m unittest tests.test_mlx_v2_adapter   (needs numpy, like the v1 adapter; no MLX)."""
import asyncio
import json
import logging
import queue
import tempfile
import os
import sys
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from sophon_live import mlx_adapter, mlx_v2_adapter
from sophon_live.mlx_adapter import MlxEngine
from sophon_live.mlx_v2_adapter import MlxV2Adapter, load_v2


class FakeTTS:
    sample_rate = 24000


class FakeBrain:
    """The v2 Brain as the adapter sees it: built with (root, lang, voice), warmed up once; no set_instructions, no submit."""
    def __init__(self, root, lang="en", voice="chelsie", **kw):
        self.args = (root, lang, voice); self.kw = kw; self.tts = FakeTTS(); self.warm = False

    def warmup(self):
        self.warm = True


class FakeSession:
    """The v2 Session's surface: (brain, play, log), a worker thread started in __init__, jobs/lock/reply, feed().
    A ("reply", fn) job runs fn on the worker; ("stop", None) ends the worker, as the v2 engine's _worker does."""
    def __init__(self, brain, play, log=print):
        self.b, self.play, self.log = brain, play, log
        self.jobs = queue.Queue(); self.lock = threading.Lock(); self.reply = None; self.history = []; self.fed = []
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            kind, arg = self.jobs.get()
            if kind == "stop":
                return
            if kind == "reply":
                arg()

    def feed(self, f):
        self.fed.append(f)


def fake_engine(settled):
    m = types.ModuleType("engine")
    m.Brain, m.Session = FakeBrain, FakeSession
    m.settle = lambda obj: settled.append((obj, threading.get_ident()))
    return m


def reply(**kw):
    r = {"cancel": False, "done": False, "t_out": None, "gen_s": 0.0}
    r.update(kw)
    return r


class V2Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved_engine = sys.modules.get("engine")
        self.settled = []
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        open(os.path.join(self.tmp.name, "engine.py"), "w").close()   # load_v2 checks that the v2 package has one
        eng = fake_engine(self.settled); eng.__file__ = os.path.join(os.path.realpath(self.tmp.name), "engine.py")
        sys.modules["engine"] = eng
        p = mock.patch.dict(os.environ, {"SOPHON_MAC_V2_DIR": self.tmp.name}); p.start(); self.addCleanup(p.stop)
        saved_path = list(sys.path); self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved_path))
        self.saved_slot = (MlxEngine.brain, MlxEngine.lang, MlxEngine.busy)
        MlxEngine.brain, MlxEngine.lang, MlxEngine.busy = FakeBrain("/m"), "en", False
        MlxEngine.free.set()
        self.adapters = []

    async def asyncTearDown(self):
        for a in self.adapters:
            if not a._closed:                    # MlxAdapter.close() has no second-close guard (findings V2-09)
                await a.close()

    def tearDown(self):
        if self.saved_engine is None:
            sys.modules.pop("engine", None)
        else:
            sys.modules["engine"] = self.saved_engine
        MlxEngine.brain, MlxEngine.lang, MlxEngine.busy = self.saved_slot
        MlxEngine.free.set()

    async def started(self, tools=(), instructions="", lang="en"):
        a = MlxV2Adapter()
        self.adapters.append(a)
        await a.start(instructions=instructions, voice="chelsie", lang=lang, tools=list(tools), history=[])
        return a

    async def drain(self, a):
        await asyncio.sleep(0.02)                # items arrive through call_soon_threadsafe
        out = []
        while not a.q.empty():
            out.append(a.q.get_nowait())
        return out


class Start(V2Base):
    async def test_start_takes_the_slot_with_a_plain_session(self):
        a = await self.started()
        self.assertTrue(MlxEngine.busy)
        self.assertIsInstance(a.sess, FakeSession)
        self.assertIs(a.sess.b, MlxEngine.brain)
        self.assertFalse(a.sess.stopped.is_set())

    async def test_declared_tools_are_ignored_with_a_warning(self):
        with self.assertLogs("sophon_live.mlx", logging.WARNING) as cm:
            a = await self.started(tools=[{"type": "function", "name": "consult"}])
        self.assertTrue(any("function calling" in m for m in cm.output))
        self.assertFalse(await a.tool_result("call_1", "x"))

    async def test_instructions_are_accepted_and_noted_once(self):
        with self.assertLogs("sophon_live.mlx", logging.INFO) as cm:
            a = await self.started(instructions="Be brief.")
            self.assertEqual(await a.set_instructions("Be very brief."), (True, None))
            self.assertEqual(await a.set_instructions("Again."), (True, None))
        self.assertEqual(sum("not applied" in m for m in cm.output), 1)

    async def test_second_session_waits_for_the_first_to_close(self):
        a = await self.started()
        b = MlxV2Adapter(); self.adapters.append(b)
        task = asyncio.create_task(b.start(instructions="", voice="chelsie", lang="en", tools=[], history=[]))
        await asyncio.sleep(0.05)
        self.assertFalse(task.done())
        await a.close()
        await asyncio.wait_for(task, 2)
        self.assertTrue(MlxEngine.busy)
        self.assertIsNot(b.sess, a.sess)

    async def test_audio_reaches_the_session_in_20_ms_frames(self):
        a = await self.started()
        await a.send_audio(np.zeros(700, np.float32))
        self.assertEqual([len(f) for f in a.sess.fed], [320, 320])


class Events(V2Base):
    async def test_reply_text_then_done_in_the_reply_that_played(self):
        a = await self.started()
        a._log(json.dumps({"ev": "reply_start"}))
        a._play(np.zeros(240, np.float32))
        a._log(json.dumps({"ev": "reply_done", "text": "Hello there.", "cancelled": False}))
        out = await self.drain(a)
        self.assertEqual([o["t"] for o in out], ["audio", "text", "done"])
        self.assertEqual(len({o["rid"] for o in out}), 1)
        self.assertEqual(out[1]["delta"], "Hello there.")
        self.assertEqual(out[2]["status"], "completed")

    async def test_a_cut_reply_sends_no_text(self):
        a = await self.started()
        a._log(json.dumps({"ev": "reply_start"}))
        a._log(json.dumps({"ev": "reply_done", "text": "Hello there.", "cancelled": True}))
        out = await self.drain(a)
        self.assertEqual([o["t"] for o in out], ["done"])
        self.assertEqual(out[0]["status"], "cancelled")

    async def test_engine_error_becomes_an_error_event(self):
        a = await self.started()
        a._log(json.dumps({"ev": "error", "where": "reply", "err": "RuntimeError('x')"}))
        out = await self.drain(a)
        self.assertEqual(out[0]["t"], "error")


class CancelAndClose(V2Base):
    async def test_response_cancel_cuts_and_keeps_what_was_heard(self):
        a = await self.started()
        r = reply(t_out=time.time() - 1.25, gen_s=4.0)          # 1.0 s of 4.0 s played
        a.sess.reply = r
        self.assertTrue(await a.cancel())
        self.assertTrue(r["cancel"])
        played, frac = r["cut"]
        self.assertAlmostEqual(played, 1.0, delta=0.1); self.assertAlmostEqual(frac, 0.25, delta=0.03)
        self.assertEqual([o["t"] for o in await self.drain(a)], ["cancel"])
        self.assertFalse(await a.cancel())                       # already cut

    async def test_response_cancel_after_playback_ended_does_nothing(self):
        a = await self.started()
        a.sess.reply = reply(done=True, t_out=time.time() - 5.0, gen_s=2.0)
        self.assertFalse(await a.cancel())
        self.assertEqual(await self.drain(a), [])

    async def test_close_cuts_the_reply_stops_the_worker_and_frees_the_slot(self):
        a = await self.started()
        r = reply()
        a.sess.reply = r
        running = threading.Event()

        def job():                               # a reply that only ends when it is cut, as Brain._reply checks cancelled()
            running.set()
            while not r["cancel"]:
                time.sleep(0.005)
        a.sess.jobs.put(("reply", job))
        self.assertTrue(running.wait(1))
        await a.close()
        self.assertTrue(r["cancel"])
        self.assertTrue(a.sess.stopped.is_set())
        self.assertFalse(MlxEngine.busy)
        self.assertTrue(MlxEngine.free.is_set())

    async def test_nothing_is_queued_after_close(self):
        a = await self.started()
        await a.close()
        a._play(np.zeros(240, np.float32))
        self.assertEqual(await self.drain(a), [])


class Load(V2Base):
    def test_load_settles_on_the_loading_thread_and_passes_no_sys_prompt(self):
        load_v2("/m", "de", "chelsie")
        b = MlxEngine.brain
        self.assertTrue(b.warm)
        self.assertEqual(b.args, ("/m", "de", "chelsie")); self.assertEqual(b.kw, {})
        self.assertEqual(self.settled, [(b, threading.get_ident())])
        self.assertEqual(MlxEngine.lang, "de")

    def test_load_refuses_a_talker_at_another_rate(self):
        before = MlxEngine.brain
        FakeTTS.sample_rate = 22050
        try:
            with self.assertRaises(RuntimeError):
                load_v2("/m", "en", "chelsie")
        finally:
            FakeTTS.sample_rate = 24000
        self.assertIs(MlxEngine.brain, before)


    def test_function_calling_is_off_unless_the_switch_is_set(self):
        import sophon_live.mlx_v2_adapter as m
        asked = []
        self.addCleanup(setattr, MlxEngine, "tool_config", None); self.addCleanup(setattr, MlxEngine, "fills", {})

        class Mixin:
            pass

        class Config:
            call_fill = False

            @classmethod
            def from_env(cls):
                return cls()
        sys.modules["engine"].make_prompt_cache = lambda *a, **k: None
        with mock.patch.object(m, "_tool_modules", lambda mac: asked.append(mac) or (Mixin, Config)):
            for value in (None, "0", "", "true"):
                env = {} if value is None else {"SOPHON_MAC_V2_TOOLS": value}
                with mock.patch.dict(os.environ, env):
                    if value is None:
                        os.environ.pop("SOPHON_MAC_V2_TOOLS", None)
                    load_v2("/m", "en", "chelsie")
                self.assertIsNone(MlxEngine.tool_config, value)
                self.assertIs(type(MlxEngine.brain), FakeBrain, value)      # the engine's own Brain, as without the tool path
            self.assertEqual(asked, [])                                      # off: the tool path is not even imported
            with mock.patch.dict(os.environ, {"SOPHON_MAC_V2_TOOLS": "1"}):
                load_v2("/m", "en", "chelsie")
            self.assertIsInstance(MlxEngine.tool_config, Config)
            self.assertIsInstance(MlxEngine.brain, Mixin); self.assertIsInstance(MlxEngine.brain, FakeBrain)
            self.assertEqual(len(asked), 1)

    def test_load_refuses_without_an_engine_file(self):
        os.remove(os.path.join(self.tmp.name, "engine.py"))
        with self.assertRaisesRegex(RuntimeError, "no v2 engine.py"):
            load_v2("/m", "en", "chelsie")

    def test_load_refuses_an_engine_imported_from_elsewhere(self):
        sys.modules["engine"].__file__ = "/elsewhere/engine.py"
        with self.assertRaisesRegex(RuntimeError, "already imported"):
            load_v2("/m", "en", "chelsie")

    def test_load_refuses_an_engine_without_the_patch(self):
        del sys.modules["engine"].settle
        with self.assertRaisesRegex(RuntimeError, "lacks settle"):
            load_v2("/m", "en", "chelsie")


def _wav(path, seconds, rate=16000):
    import wave
    with wave.open(path, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "not compressed")); w.writeframes(b"\0\0" * int(seconds * rate))
    return path


class VoiceReference(V2Base):
    """--mlx-voice as a recording to clone: checked before the model loads, and only ever set by whoever starts the gateway."""
    def setUp(self):
        super().setUp()
        self.root = tempfile.TemporaryDirectory(); self.addCleanup(self.root.cleanup)
        self.ref = _wav(os.path.join(self.root.name, "my voice.wav"), 6.0)
        self.enc = os.path.join(self.root.name, mlx_v2_adapter.SPEAKER_ENCODER)
        open(self.enc, "w").close()

    def test_a_built_in_name_is_passed_on_untouched_and_nothing_is_checked(self):
        os.remove(self.enc)
        for name in ("chelsie", "serena", ""):
            self.assertIsNone(mlx_v2_adapter.voice_reference(name, self.root.name, self.tmp.name))
        load_v2(self.root.name, "en", "serena")
        self.assertEqual(MlxEngine.brain.args, (self.root.name, "en", "serena"))

    def test_a_recording_reaches_the_brain_as_its_real_path(self):
        load_v2(self.root.name, "en", self.ref)
        self.assertEqual(MlxEngine.brain.args, (self.root.name, "en", os.path.realpath(self.ref)))
        self.assertTrue(MlxEngine.brain.warm)

    def test_the_encoder_may_sit_in_the_engine_folder(self):
        os.rename(self.enc, os.path.join(self.tmp.name, mlx_v2_adapter.SPEAKER_ENCODER))
        self.assertEqual(mlx_v2_adapter.voice_reference(self.ref, self.root.name, self.tmp.name), os.path.realpath(self.ref))

    def test_a_missing_recording_is_refused_before_the_model_loads(self):
        before = MlxEngine.brain
        for v in (os.path.join(self.root.name, "nobody.wav"), "nobody.wav", "voices/anna"):
            with self.assertRaisesRegex(RuntimeError, "no such recording"):
                load_v2(self.root.name, "en", v)
        self.assertIs(MlxEngine.brain, before)

    def test_refused_without_the_speaker_encoder(self):
        os.remove(self.enc)
        before = MlxEngine.brain
        with self.assertRaisesRegex(RuntimeError, "speaker_encoder.safetensors"):
            load_v2(self.root.name, "en", self.ref)
        self.assertIs(MlxEngine.brain, before)

    def test_refused_when_too_short_or_not_audio(self):
        short = _wav(os.path.join(self.root.name, "short.wav"), 1.5)
        with self.assertRaisesRegex(RuntimeError, "too short"):
            load_v2(self.root.name, "en", short)
        junk = os.path.join(self.root.name, "junk.wav")
        with open(junk, "w") as f:
            f.write("not audio")
        with self.assertRaisesRegex(RuntimeError, "not a readable"):
            load_v2(self.root.name, "en", junk)

    def test_a_long_recording_loads_with_a_warning(self):
        long = _wav(os.path.join(self.root.name, "long.wav"), 20.0)
        with self.assertLogs("sophon_live.mlx", level="WARNING") as cm:
            load_v2(self.root.name, "en", long)
        self.assertTrue(any("first 12 s" in m for m in cm.output))
        self.assertEqual(MlxEngine.brain.args[2], os.path.realpath(long))

    async def test_a_clients_voice_never_reaches_the_engine(self):
        load_v2(self.root.name, "en", "chelsie")
        brain = MlxEngine.brain
        a = MlxV2Adapter(); self.adapters.append(a)
        await a.start(instructions="", voice=self.ref, lang="en", tools=[], history=[])   # what a session.update could carry
        self.assertIs(MlxEngine.brain, brain)
        self.assertEqual(brain.args, (self.root.name, "en", "chelsie"))
        self.assertIs(a.sess.b, brain)


class DefaultFolder(unittest.TestCase):
    def test_default_is_the_repository_mac_v2_with_the_changes(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SOPHON_MAC_V2_DIR", None)
            d = mlx_v2_adapter.mac_v2_dir()
        self.assertEqual(d, os.path.realpath(os.path.join(root, "mac_v2")))
        src = open(os.path.join(d, "engine.py"), encoding="utf-8").read()   # read, not imported: engine.py needs MLX
        self.assertIn("\ndef settle(", src)
        self.assertIn('if kind == "stop": return', src)

    def test_the_override_wins(self):
        with mock.patch.dict(os.environ, {"SOPHON_MAC_V2_DIR": "/somewhere/else"}):
            self.assertEqual(mlx_v2_adapter.mac_v2_dir(), os.path.realpath("/somewhere/else"))


class V1Untouched(unittest.TestCase):
    def test_v2_uses_only_these_v1_internals(self):
        # mlx_v2_adapter relies on these names of mlx_adapter; a rename there must fail here, not at run time
        for name in ("_put", "_rid_now", "_play", "_on_text", "_log", "send_audio", "cancel", "tool_result", "close"):
            self.assertTrue(callable(getattr(mlx_adapter.MlxAdapter, name)), name)
        self.assertTrue(callable(mlx_adapter._slot_wait_s))
        a = mlx_adapter.MlxAdapter()
        self.assertFalse(a._closed); self.assertFalse(a._owns)


if __name__ == "__main__":
    unittest.main()

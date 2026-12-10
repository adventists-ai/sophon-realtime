"""MlxAdapter.start() waits, bounded by SOPHON_LIVE_SLOT_WAIT_S, for the previous conversation to give the model back, instead of
refusing a quick reconnect. A stand-in replaces mac/engine.py's Session: no model, no network.
Run from live/: python3 -m unittest discover -s tests -q"""
import asyncio, os, sys, threading, time, types, unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SOPHON_LIVE_GROUND", "0")
from sophon_live import mlx_adapter


async def until(pred, timeout=1.0, step=0.005):
    """Poll pred() on the event loop until it is true or the timeout passes; returns its last value."""
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() >= end:
            return pred()
        await asyncio.sleep(step)
    return True


class FakeSession:
    """mac/engine.py's Session as MlxAdapter uses it: its worker has already stopped when close() waits for it."""
    def __init__(self, *a, **kw): self.stopped = threading.Event(); self.stopped.set()
    def close(self): pass


class SlotWait(unittest.IsolatedAsyncioTestCase):
    """MlxAdapter.start() waits, bounded by SOPHON_LIVE_SLOT_WAIT_S, for the previous conversation to give the model back."""
    KW = dict(instructions="Be brief.", voice="chelsie", lang="en", tools=[], history=[])

    async def asyncSetUp(self):
        E = mlx_adapter.MlxEngine
        for attr, value in (("brain", types.SimpleNamespace(set_instructions=lambda text: None)), ("lang", "en"), ("busy", False),
                            ("free", threading.Event())):
            p = mock.patch.object(E, attr, value); p.start(); self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"SOPHON_LIVE_SLOT_WAIT_S": "5"}); p.start(); self.addCleanup(p.stop)   # bounds a broken test
        eng = types.ModuleType("engine"); eng.Session = FakeSession          # start() does `from engine import Session`
        prev = sys.modules.get("engine"); sys.modules["engine"] = eng
        self.addCleanup(lambda: sys.modules.__setitem__("engine", prev) if prev is not None else sys.modules.pop("engine", None))

    async def holder(self):
        a = mlx_adapter.MlxAdapter(); await a.start(**self.KW)
        self.assertTrue(a._owns)
        return a

    def waiter(self):
        b = mlx_adapter.MlxAdapter()
        return b, asyncio.create_task(b.start(**self.KW))

    async def test_a_start_waits_for_the_previous_conversation(self):
        a = await self.holder()
        b, t = self.waiter()
        await asyncio.sleep(0.05)
        self.assertFalse(t.done(), "the second start did not wait for the slot")
        await a.close()
        await asyncio.wait_for(t, 2)
        self.assertTrue(b._owns); self.assertTrue(mlx_adapter.MlxEngine.busy)
        await b.close()
        self.assertFalse(mlx_adapter.MlxEngine.busy)

    async def test_the_wait_times_out_and_refuses(self):
        a = await self.holder()
        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {"SOPHON_LIVE_SLOT_WAIT_S": "0.05"}):
            with self.assertRaisesRegex(RuntimeError, "one conversation at a time"):
                await mlx_adapter.MlxAdapter().start(**self.KW)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(a._owns); self.assertTrue(mlx_adapter.MlxEngine.busy)
        await a.close()

    async def test_two_waiters_end_with_exactly_one_owner(self):
        a = await self.holder()
        (b, tb), (c, tc) = self.waiter(), self.waiter()
        await asyncio.sleep(0.05)
        await a.close()
        res = await asyncio.wait_for(asyncio.gather(tb, tc, return_exceptions=True), 2)
        owners = [x for x in (b, c) if x._owns]
        self.assertEqual(len(owners), 1, res)
        self.assertEqual(sum(isinstance(r, RuntimeError) for r in res), 1, res)
        self.assertTrue(mlx_adapter.MlxEngine.busy)
        await owners[0].close()
        self.assertFalse(mlx_adapter.MlxEngine.busy)

    async def test_a_session_closed_while_waiting_does_not_take_the_slot(self):
        a = await self.holder()
        b, t = self.waiter()
        await asyncio.sleep(0.05)
        await b.close()                                         # the client left during the wait
        await a.close()
        with self.assertRaisesRegex(RuntimeError, "closed while waiting"):
            await asyncio.wait_for(t, 2)
        self.assertFalse(b._owns); self.assertFalse(mlx_adapter.MlxEngine.busy)


    async def test_a_worker_that_does_not_stop_is_logged(self):
        class Stuck(FakeSession):
            def __init__(self, *a, **kw): self.stopped = threading.Event()
        with mock.patch.object(sys.modules["engine"], "Session", Stuck), mock.patch.object(mlx_adapter, "CLOSE_WAIT_S", 0.05):
            a = mlx_adapter.MlxAdapter(); await a.start(**self.KW)
            with self.assertLogs("sophon_live.mlx", "WARNING") as logs:
                await a.close()
        self.assertTrue(any("has not stopped" in m for m in logs.output), logs.output)
        self.assertFalse(mlx_adapter.MlxEngine.busy)

if __name__ == "__main__":
    unittest.main()

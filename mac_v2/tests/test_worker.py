"""The Session worker settles the shared Brain after every job and returns on a ("stop", None) job, so a closed session's
worker ends and two workers never share the model. Needs MLX (engine imports it), no model, so it is skipped elsewhere.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os, queue, sys, threading, unittest
from unittest import mock
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
except ImportError as exc:                       # MLX is only installable on Apple silicon
    engine = None; SKIP = str(exc)
else:
    import engine                                # with MLX present, a broken engine import fails here rather than skipping


@unittest.skipIf(engine is None, "needs MLX: " + (SKIP if engine is None else ""))
class Worker(unittest.TestCase):
    def session(self, *jobs):
        s = engine.Session.__new__(engine.Session)           # no Brain, no worker thread
        s.b = object(); s.jobs = queue.Queue(); s.ev = lambda *a, **kw: None
        for j in jobs: s.jobs.put(j)
        return s

    def run_worker(self, s):
        t = threading.Thread(target=s._worker, daemon=True); t.start(); t.join(5)
        return t

    def test_settles_after_each_job_and_returns_on_stop(self):
        s = self.session(("noop", None), ("noop", None), ("stop", None))
        with mock.patch.object(engine, "settle") as settle:
            t = self.run_worker(s)
        self.assertFalse(t.is_alive())
        self.assertEqual(settle.call_count, 2)
        self.assertTrue(all(c.args == (s.b,) for c in settle.call_args_list))

    def test_settles_after_a_failing_job(self):
        s = self.session(("resume", None), ("stop", None))
        s._run_resume = lambda arg: (_ for _ in ()).throw(RuntimeError("boom"))
        with mock.patch.object(engine, "settle") as settle:
            t = self.run_worker(s)
        self.assertFalse(t.is_alive()); self.assertEqual(settle.call_count, 1)


if __name__ == "__main__":
    unittest.main()

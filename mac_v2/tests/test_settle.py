"""settle(): MLX binds an unevaluated array to the stream of the thread that built it, so a lazy array left on the shared Brain by
one session's worker thread fails in the next session's thread. Needs MLX (Apple silicon), no model, so it is skipped elsewhere.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os, sys, threading, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core as mx
except ImportError as exc:                       # MLX is only installable on Apple silicon
    mx = None; SKIP = str(exc)
else:
    from engine import settle                    # with MLX present, a broken engine import fails here rather than skipping
class Cache:
    def __init__(self): self.keys = None
    def update_and_fetch(self, k, v): pass
    @property
    def state(self): return (self.keys,)
class Brain: pass
def run(f):
    r = {}
    def g():
        try: r["v"] = f()
        except Exception as e: r["e"] = e
    t = threading.Thread(target=g); t.start(); t.join(); return r
@unittest.skipIf(mx is None, "needs MLX: " + (SKIP if mx is None else ""))
class T(unittest.TestCase):
    def build(self, b):
        c = Cache(); c.keys = mx.ones((2, 3)) * 2; b.hS = [c]; b.emb = {"k": mx.ones((3,)) + 1}; b.x = mx.zeros((1,)) - 1
    def bound_to_thread(self, r):
        # documents MLX's current behavior (mlx 0.32.5); a later MLX that no longer binds lazy arrays to their thread is not a failure here
        if "e" not in r: self.skipTest("this MLX build does not bind unevaluated arrays to the thread that built them")
    def test_without_settle_fails(self):
        b = Brain(); run(lambda: self.build(b))
        self.bound_to_thread(run(lambda: mx.eval(b.hS[0].keys + 1)))
    def test_arrays_cache(self):
        from mlx_lm.models.cache import ArraysCache
        b = Brain()
        def build():
            c = ArraysCache(2); c[0] = mx.ones((1, 4)) * 3; c[1] = mx.zeros((1, 4)) + 2; b.hT = [c]; settle(b)
        run(build)
        self.assertNotIn("e", run(lambda: mx.eval(b.hT[0][0] + b.hT[0][1])))
    def test_arrays_cache_without_settle_fails(self):
        from mlx_lm.models.cache import ArraysCache
        b = Brain()
        def build():
            c = ArraysCache(2); c[0] = mx.ones((1, 4)) * 3; c[1] = mx.zeros((1, 4)) + 2; b.hT = [c]
        run(build)
        self.bound_to_thread(run(lambda: mx.eval(b.hT[0][0] + 1)))
    def test_with_settle_ok(self):
        b = Brain(); run(lambda: (self.build(b), settle(b)))
        for f in (lambda: mx.eval(b.hS[0].keys + 1), lambda: mx.eval(b.emb["k"] * 2), lambda: mx.eval(b.x + 1)):
            self.assertNotIn("e", run(f))
if __name__ == "__main__":
    unittest.main()

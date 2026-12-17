"""charstream edges (#36): fade-in at the start of each synthesis, end after 1 s of quiet once the text is read, runaway cap.
Runs without MLX or a model: mlx is stubbed and the talker is replaced by a scripted one.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os, sys, types, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
    import charstream as cs
except ImportError:                                      # no MLX: stub it for this import only, so the other tests still skip
    m = types.ModuleType("mlx"); m.core = types.ModuleType("mlx.core"); sys.modules["mlx"] = m; sys.modules["mlx.core"] = m.core
    try:
        import charstream as cs
    finally:
        del sys.modules["mlx"], sys.modules["mlx.core"]

SR = 24000; FRAME = SR // 12                               # one talker step ~ 80 ms of audio


class Scripted(cs.StreamTTS):
    """talker that never emits its end token; audio per step comes from `level(step)`"""
    def __init__(self, level, n_tok=5, **kw):
        self.sr = SR; self.chunk = 1; self.k = 0.0; self.level = level; self.n_tok = n_tok
        for k, v in dict(fade_ms=cs.FADE_MS, end_quiet_s=cs.END_QUIET_S, cap_per_tok=cs.CAP_PER_TOK, cap_extra=cs.CAP_EXTRA).items():
            setattr(self, k, kw.get(k, v))
    def open(self):
        self.text = ""; self.ids = []; self.trail = []; self.closed = False; self.eos_fed = False; self.done = False
        self.started = False; self.waiting = False; self.steps = 0; self.open_ = True; self.out = []
        self.faded = False; self.quiet = 0.0; self.ended = False
    def push(self, text): self.ids = list(range(self.n_tok)); self.trail = [0] * self.n_tok
    def close(self): self.closed = True
    def _prefill(self): pass
    def _step(self):
        if self.trail: self.trail.pop(0)
        elif self.closed: self.eos_fed = True
        self.out.append(np.full(FRAME, self.level(self.steps), np.float32)); self.steps += 1
    def _decode(self, final=False):
        if not self.out: return None
        a = np.concatenate(self.out); self.out = []; return a


def speak(level, **kw):
    t = Scripted(level, **kw); t.open(); t.push("x"); return t, list(t.finish())


class T(unittest.TestCase):
    def test_fade_in(self):
        w = cs.fade_in(np.ones(2000, np.float32), SR, 20)
        self.assertEqual(w[0], 0.0); self.assertTrue(np.all(np.diff(w[:480]) >= 0)); self.assertTrue(np.all(w[480:] == 1.0))
        self.assertTrue(np.all(cs.fade_in(np.ones(100, np.float32), SR, 0) == 1.0))

    def test_first_chunk_only(self):
        t, chunks = speak(lambda i: 0.5 if i < 10 else 0.0)
        self.assertEqual(chunks[0][0], 0.0); self.assertEqual(chunks[0][480], 0.5)
        self.assertTrue(all(c[0] == 0.5 for c in chunks[1:10]))                     # later chunks are not faded

    def test_quiet_after_text_ends(self):
        t, chunks = speak(lambda i: 0.5 if i < 10 else 0.0)                       # speech, then silence, no end token
        quiet = sum(len(c) for c in chunks[10:]) / SR
        self.assertTrue(t.done); self.assertGreaterEqual(quiet, 1.0); self.assertLess(quiet, 1.0 + 2 * FRAME / SR)

    def test_pause_before_the_text_is_read_does_not_end(self):
        t, chunks = speak(lambda i: 0.0 if i < 4 else (0.5 if i < 30 else 0.0), n_tok=6)   # quiet while text is still being read
        self.assertTrue(any(c[0] == 0.5 for c in chunks))

    def test_runaway_cap(self):
        t, chunks = speak(lambda i: 0.01)                                           # never quiet (about -40 dBFS), never ends
        self.assertEqual(t.steps, cs.CAP_PER_TOK * 5 + cs.CAP_EXTRA)

    def test_off(self):
        t, chunks = speak(lambda i: 0.5 if i < 10 else 0.0, fade_ms=0, end_quiet_s=0, cap_per_tok=0)
        self.assertEqual(chunks[0][0], 0.5); self.assertEqual(t.steps, 3000)        # the old behaviour: finish() runs to max_steps


if __name__ == "__main__":
    unittest.main()

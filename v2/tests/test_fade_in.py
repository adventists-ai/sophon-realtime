"""Fade-in at the start of every synthesis (fade_in in v2/engine/gateway.py).
Run: python3 -m unittest v2.tests.test_fade_in   (numpy only)
"""
import os, unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _fade():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("FADE_MS = ")
    j = s.index("\ndef mb_put", i)
    ns = {"np": np, "E": lambda k, d=None: d}
    exec(s[i:j], ns)
    return ns["fade_in"]


class FadeIn(unittest.TestCase):
    fade = staticmethod(_fade())

    def test_ramp_then_unchanged(self):
        x = np.full(2400, 10000, "<i2")
        y = np.frombuffer(self.fade(x.tobytes()), "<i2")
        self.assertEqual(len(y), len(x))
        self.assertEqual(int(y[0]), 0)
        self.assertTrue(np.all(np.diff(y[:480].astype(int)) >= 0))   # 20 ms at 24 kHz rises monotonically
        self.assertTrue(np.array_equal(y[480:], x[480:]))            # the rest is untouched

    def test_short_and_empty_chunks(self):
        self.assertEqual(self.fade(b""), b"")
        y = np.frombuffer(self.fade(np.full(100, 8000, "<i2").tobytes()), "<i2")
        self.assertEqual(len(y), 100)
        self.assertEqual(int(y[0]), 0)


if __name__ == "__main__":
    unittest.main()

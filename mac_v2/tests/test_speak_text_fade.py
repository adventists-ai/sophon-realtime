"""The tool path's full-text synthesis (tts_text.speak_text: later sentences, the answer to a result, the fill line) fades in
its first charstream.FADE_MS as charstream.StreamTTS does. A fake model; charstream needs MLX to import, so these are skipped
without it. Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
    NO_MLX = None
except ImportError:
    NO_MLX = "needs MLX (charstream imports mlx.core)"

import tts_text


class FakeTTS:
    sample_rate = 24000

    def __init__(self, chunks):
        self.chunks = chunks; self.calls = []

    def generate(self, **kw):
        self.calls.append(kw)
        for c in self.chunks:
            yield types.SimpleNamespace(audio=c)


@unittest.skipIf(NO_MLX, NO_MLX or "")
class SpeakTextFade(unittest.TestCase):
    def run_one(self, chunks):
        out = []
        audio, stats = tts_text.speak_text(FakeTTS(chunks), "chelsie", "Hello there.", out.append, lambda: False, lang="english")
        return audio, out

    def test_the_first_20_ms_fade_in_and_nothing_after(self):
        from charstream import FADE_MS
        n = int(24000 * FADE_MS / 1000)
        audio, out = self.run_one([np.ones(2400, np.float32), np.ones(2400, np.float32)])
        self.assertEqual(n, 480)
        self.assertEqual(out[0][0], 0.0)
        self.assertTrue(np.all(np.diff(out[0][:n]) >= 0))                     # a rising ramp
        self.assertTrue(np.all(out[0][n:] == 1.0))
        self.assertTrue(np.all(out[1] == 1.0))                                # only the start of the synthesis
        self.assertTrue(np.array_equal(audio, np.concatenate(out)))          # the returned audio is what was emitted

    def test_an_empty_first_chunk_does_not_use_up_the_fade(self):
        audio, out = self.run_one([np.zeros(0, np.float32), np.ones(2400, np.float32)])
        self.assertEqual([len(x) for x in out], [0, 2400])
        self.assertEqual(out[1][0], 0.0)


if __name__ == "__main__":
    unittest.main()

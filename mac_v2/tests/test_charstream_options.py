"""charstream.StreamTTS options: the end bound and the defaults that keep the chat reply's synthesis as it was. Needs MLX (charstream
imports it), no model, so it is skipped elsewhere. Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import inspect
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
except ImportError as exc:                       # MLX is only installable on Apple silicon
    charstream = None; SKIP = str(exc)
else:
    import charstream                            # with MLX present, a broken import fails here rather than skipping


@unittest.skipIf(charstream is None, "needs MLX: " + (SKIP if charstream is None else ""))
class Options(unittest.TestCase):
    def test_defaults_keep_the_chat_synthesis(self):
        p = inspect.signature(charstream.StreamTTS.__init__).parameters
        self.assertEqual(p["temperature"].default, 0.7)
        self.assertEqual(p["cap"].default, "none")
        self.assertIs(p["rep_whole"].default, False)
        self.assertEqual(p["min_new_tokens"].default, 0)
        for k in ("sub_temperature", "sub_top_k", "sub_top_p"):
            self.assertIsNone(p[k].default)      # None: the same as the first code group, as before

    def test_end_bound(self):
        self.assertIsNone(charstream.end_bound("Hello there.", "none"))
        self.assertEqual(charstream.end_bound("Hello there.", "release"), 12 * 12 + 60)
        self.assertEqual(charstream.end_bound("", "release"), 12 + 60)
        self.assertEqual(charstream.end_bound("Hello there.", "release", (1.3, 12)), int(math.ceil(1.3 * 12 + 12)))
        self.assertEqual(charstream.end_bound("x", "release", (100.0, 0)), 12 + 60)     # never above the release bound

    def test_close_sets_the_bound(self):
        st = charstream.StreamTTS.__new__(charstream.StreamTTS)     # no model: only what close() reads
        st._release = lambda: None
        st.text = "Your train leaves at seven forty-two."
        st.cap, st.char_cap = "release", None; st.close()
        self.assertEqual(st.limit, 12 * len(st.text) + 60)
        st.char_cap = (1.4, 12); st.close()
        self.assertEqual(st.limit, int(math.ceil(1.4 * len(st.text) + 12)))
        st.cap = "none"; st.close()
        self.assertIsNone(st.limit)


if __name__ == "__main__":
    unittest.main()

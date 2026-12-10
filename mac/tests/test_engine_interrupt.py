"""Session.interrupt(): a client's response.cancel stops the reply like a barge-in. Uses the scripted stand-in from test_engine_tools.
Needs MLX (Apple silicon) to import engine.py, so it is skipped elsewhere. Run from the repository root: python3 -m unittest discover -s mac/tests -q"""
import time, unittest

import test_engine_tools as t
from test_engine_tools import AUDIO, engine, np


@unittest.skipIf(engine is None, "MLX not available")
class Interrupt(unittest.TestCase):
    session, wait_for, start = t.ToolRoundTrip.session, t.ToolRoundTrip.wait_for, t.ToolRoundTrip.start

    def test_nothing_to_stop(self):
        s = self.session([])
        self.assertFalse(s.interrupt())

    def test_a_played_reply_is_cut_in_the_history(self):
        s = self.session([("One two three four.", np.zeros(48000, np.float32), [])])     # two seconds of audio
        r = self.start(s); self.wait_for("reply_done")
        r["t_out"] = time.time() - 1.25                                                   # one second of it has been played
        self.assertTrue(s.interrupt())
        self.assertTrue(r["cancel"]); self.assertIsNone(self.played[-1])                  # play(None): the client drops what it buffered
        self.assertEqual(len(s.history), 1); self.assertTrue(s.history[0]["a_text"].startswith("One two"))
        self.assertIn("被用户打断", s.history[0]["a_text"]); self.assertLess(len(s.history[0]["a_text"]), len("One two three four.") + 12)
        self.assertFalse(s.interrupt())                                                   # already stopped
        self.wait_for("client_cancel")

    def test_a_reply_played_to_the_end_is_left_alone(self):
        s = self.session([("Done.", AUDIO(), [])])
        r = self.start(s); self.wait_for("reply_done")
        r["t_out"] = time.time() - 5
        self.assertFalse(s.interrupt()); self.assertEqual(s.history[-1]["a_text"], "Done.")


if __name__ == "__main__":
    unittest.main()

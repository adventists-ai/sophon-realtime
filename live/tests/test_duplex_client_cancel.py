"""Full-duplex client cancel (SOPHON_LIVE_DUPLEX_CANCEL, on by default): session.response.cancel drops the rest of the current reply only.
Delegations stay open, later replies play, and the gate used by half duplex is not closed. No engine, no model.
Run: python3 -m pytest -q live/tests"""
import asyncio, os, sys, time, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from collections import deque
import numpy as np
from sophon_live import gateway as gw


class FakeEngine:
    def __init__(self): self.cancels = 0; self.results = []
    async def cancel(self): self.cancels += 1
    async def tool_result(self, *a, **k): self.results.append((a, k))


def session(turn_mode=""):
    s = gw.LiveSession.__new__(gw.LiveSession)
    s.id = "sess_t"; s.engine = FakeEngine(); s.turn_mode = turn_mode; s.client_play = False; s.started = True; s.closed = False
    s.play = deque(); s.play_buf = np.zeros(0, np.int16); s.vplay_end = 0.0
    s.resp = {"r1": {"text": "hello there", "released": 5, "done": False}}
    s.deleg = {"d1": {"call_id": "c1", "t0": time.monotonic()}}
    s.bi_gap = 0; s.voiced_t = 0.0; s._delegating = {}
    return s


class DuplexCancel(unittest.IsolatedAsyncioTestCase):
    def setUp(self): self.old = gw.DUPLEX_CANCEL; gw.DUPLEX_CANCEL = True
    def tearDown(self): gw.DUPLEX_CANCEL = self.old

    async def test_drops_the_current_reply_and_nothing_else(self):
        s = session(); s.play.append(np.zeros(160, np.int16))
        await s.on_event({"type": "session.response.cancel"})
        r = s.resp["r1"]
        self.assertTrue(r["dropped"] and r["client_drop"]); self.assertEqual(r["text"], "hello")
        self.assertEqual(len(s.play), 0); self.assertEqual(s.engine.cancels, 0)   # a delegation is open: the engine is not cancelled
        self.assertFalse(getattr(s, "cancel_gate", False))                  # later replies are not gated
        self.assertFalse(s.deleg["d1"].get("cancelled")); self.assertEqual(s.engine.results, [])   # the delegation goes on

    async def test_no_open_delegation_cancels_the_engine_and_a_late_result_plays(self):
        s = session(); s.deleg = {"d1": {"call_id": "c1", "posted_final": True}}
        await s.on_event({"type": "session.response.cancel"}); self.assertEqual(s.engine.cancels, 1)
        s = session(); s.deleg["d1"]["t0"] = time.monotonic()
        await s.on_event({"type": "session.response.cancel"}); r = s.resp["r1"]
        self.assertEqual(s.engine.cancels, 0); self.assertFalse(s._may_resume(r))
        s.result_t = time.monotonic() + 0.01                                  # the result went to the engine after the cancel
        self.assertTrue(s._may_resume(r))

    async def test_the_rest_of_the_cancelled_reply_stays_dropped_until_the_user_speaks(self):
        s = session(); await s.on_event({"type": "session.response.cancel"}); r = s.resp["r1"]
        s.bi_gap = 5000
        self.assertFalse(s._may_resume(r))                                   # quiet user: still the old reply
        s.voiced_t = time.monotonic() + 0.01; s.bi_gap = 0
        self.assertFalse(s._may_resume(r))                                   # the user is speaking
        s.bi_gap = gw.UNDROP_QUIET_MS
        self.assertTrue(s._may_resume(r))                                    # spoke since the cancel and is quiet: the engine's next words play

    async def test_gateway_vad_drop_resumes_as_before(self):
        s = session(); s._drop_playback("barge-in (gateway VAD)"); r = s.resp["r1"]
        r["drop_t"] = time.monotonic() - 1; s.bi_gap = gw.UNDROP_QUIET_MS
        self.assertTrue(s._may_resume(r)); s.bi_gap = 0; self.assertFalse(s._may_resume(r))

    async def test_switch_off_or_half_duplex_keeps_the_old_path(self):
        gw.DUPLEX_CANCEL = False
        s = session(); await s.on_event({"type": "session.response.cancel"})
        self.assertTrue(s.cancel_gate); self.assertTrue(s.deleg["d1"]["cancelled"])
        gw.DUPLEX_CANCEL = True
        s = session("client"); await s.on_event({"type": "session.response.cancel"})
        self.assertTrue(s.cancel_gate); self.assertTrue(s.deleg["d1"]["cancelled"])


if __name__ == "__main__":
    unittest.main()

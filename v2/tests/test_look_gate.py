"""LOOK_THR: the camera frame goes with a reply only when what the user said needs the picture. No model: stand-ins for the look question and the reply.
Run: python3 -m pytest -q v2/tests"""
import asyncio, os, unittest
import numpy as np

GW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "gateway.py")


def _load():
    s = open(GW, encoding="utf-8").read(); ns = {"__file__": os.path.abspath(GW), "__name__": "gateway_under_test"}
    exec(compile(s[:s.rindex("web.run_app(")], GW, "exec"), ns); return ns


class _Tp:
    heard = None; reply = None


class LookGate(unittest.TestCase):
    def run_one(self, p, thr=0.1, delay=0.02, release=0.0, frame=True, stop=None, fails=False):
        """p: the answer to the look question (an exception = it failed). Returns the replies that were prepared [(with a frame, status)] and the questions asked"""
        ns = _load(); ns["LOOK_WAIT"] = 0.15; made = []; asked = []

        async def look_prob(s, a64, said):
            asked.append(said); await asyncio.sleep(delay)
            if isinstance(p, Exception): raise p
            return p
        ns["look_prob"] = look_prob

        class S(ns["Sess"]):
            def __init__(self):
                self.tp = _Tp(); self.s = None; self.opts = {} if thr is None else {"look_thr": thr}; self.last_said = "Nice shirt."; self.sid = "t"
                self.frame = (ns["time"].monotonic(), "data:image/jpeg;base64,AA") if frame else None

            async def run_reply(self, r):
                m = [bool(r["a64"].img), "prepared", False]; made.append(m)
                try:
                    if fails: m[1] = "failed"; return
                    await r["ev"].wait(); m[1] = "spoken"; m[2] = r.get("look") is not None
                except asyncio.CancelledError: m[1] = "cancelled:" + str(r.get("why"))

        async def go():
            se = S(); r = dict(released=False, gen=1, frames0=[np.zeros(1600, np.float32)], t0=0); se.tp.reply = r; se._apply(("start", r))
            await asyncio.sleep(release); r["released"] = True; se._apply(("release", r, "check"))
            if stop is not None: await asyncio.sleep(stop); se.tp.reply = None; se._apply(("stop", r, "barge_in"))
            await asyncio.sleep(0.3)
        asyncio.run(go()); self.assertFalse(any(m[2] for m in made), "spoken before the question was answered"); return [tuple(m[:2]) for m in made], asked

    def test_off_every_reply_carries_the_frame(self):
        self.assertEqual(self.run_one(0.0, thr=None), ([(True, "spoken")], []))

    def test_no_camera_no_question(self):
        self.assertEqual(self.run_one(0.9, frame=False), ([(False, "spoken")], []))

    def test_small_talk_leaves_the_frame_out(self):
        self.assertEqual(self.run_one(0.02), ([(False, "spoken")], ["Nice shirt."]))
        self.assertEqual(self.run_one(0.02, release=0.1)[0], [(False, "spoken")])

    def test_a_question_about_the_picture_gets_it(self):
        for release in (0.0, 0.1): self.assertEqual(self.run_one(0.8, release=release)[0], [(False, "cancelled:relook"), (True, "spoken")])

    def test_a_late_or_failed_answer_counts_as_needed(self):
        self.assertEqual(self.run_one(0.0, delay=1.0)[0][-1], (True, "spoken")); self.assertEqual(self.run_one(RuntimeError("x"))[0][-1], (True, "spoken"))

    def test_a_stopped_reply_is_not_prepared_again(self):
        self.assertEqual(self.run_one(0.9, delay=0.1, stop=0.03)[0], [(False, "cancelled:barge_in")])

    def test_a_reply_that_already_ended_is_not_started_again(self):
        self.assertEqual(self.run_one(0.9, fails=True)[0], [(False, "failed")])


if __name__ == "__main__": unittest.main()

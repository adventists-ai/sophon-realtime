"""A tool's result is always told: after a repeated opening line, and (TOOL_LATE=1) when the user spoke over the reply that asked for it. No model.
Run: python3 -m pytest -q v2/tests"""
import asyncio, os, unittest
from test_tool_first import _Http, _load

CL = {"call_id": "call_1", "name": "get_weather", "arguments": {"city": "Oslo"}}


class Late(unittest.TestCase):
    def late(self, answer="Oslo: it rains tomorrow.", taken=False, reply=None, later=None):
        """returns (what was said, the question put to the model)"""
        ns = _load(); said = []; seen = []
        class App(dict): pass
        async def post(s, body): seen.append(body); return {"choices": [{"message": {"content": answer}}]}
        ns["post"] = post
        async def go():
            se = ns["Sess"](None, {"s": None}); se.hist = [{"user": "UklGRg==", "text": "Let me check the weather."}]
            async def say(t): said.append(t)
            se.say = say
            if taken: se.call_taken.add("call_1")
            if reply: se.tp.reply = reply; reply["task"] = asyncio.create_task(asyncio.sleep(9))
            t = asyncio.create_task(se.late(CL, "rain"))
            await asyncio.sleep(0.15)
            if later: self.assertEqual(said, []); later(se, reply)
            await asyncio.wait_for(t, 5)
        asyncio.run(go()); return said, seen

    def test_told_when_nobody_speaks(self):
        said, seen = self.late(); self.assertEqual(said, ["Oslo: it rains tomorrow."]); q = seen[0]["messages"][-1]["content"]; self.assertIn("Oslo", q); self.assertIn("rain", q)
    def test_not_when_the_user_dropped_it(self): self.assertEqual(self.late("NO")[0], []); self.assertEqual(self.late("<wait>")[0], [])
    def test_an_answer_starting_with_no_is_told(self): self.assertEqual(self.late("Nothing but rain in Oslo.")[0], ["Nothing but rain in Oslo."])
    def test_not_when_a_later_reply_took_the_call(self): self.assertEqual(self.late(taken=True), ([], []))
    def test_waits_until_the_next_reply_has_decided(self):
        st = dict(done=False, closed=False, calls=[])
        said, seen = self.late(reply=dict(released=True, quiet=True, st=st, a64="UklGRg==", said="Let me check the time."), later=lambda se, r: st.update(done=True))
        self.assertEqual(len(said), 1); self.assertIn("Let me check the time.", str(seen[0]["messages"]))
    def test_a_reply_that_is_speaking_goes_first(self):
        r = dict(released=True, st=dict(done=True, closed=True, calls=[]), a64="", said="It is 3:20.")
        self.assertEqual(self.late(reply=r, later=lambda se, r: r["task"].cancel())[0], ["Oslo: it rains tomorrow."])
    def test_the_next_reply_makes_the_same_call(self):
        st = dict(done=False, closed=False, calls=[])
        self.assertEqual(self.late(reply=dict(released=True, st=st, a64="", said=""), later=lambda se, r: (se.call_taken.add("call_1"), st.update(calls=[CL])))[0], [])


class Owner(unittest.TestCase):
    def test_the_waiting_reply_is_known(self):
        ns = _load(); owner = {}
        async def go():
            async def emit(e): pass
            st = dict(text="", ntok=0, done=False, closed=False, cut=False, base="", calls=[], tool_msgs=[], pending={}, open_calls={}, silent=set(), says={}, reuse={}, owner=owner, taken=set(), emit=emit, lang="en",
                      tools=ns["norm_tools"]([{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]))
            t = asyncio.create_task(ns["thinker_tools"](_Http(), [], "", st)); await asyncio.sleep(0.05); cid = st["calls"][0]["call_id"]
            self.assertIs(owner[cid], st); st["pending"][cid].set_result("rain"); await asyncio.wait_for(t, 5)
        asyncio.run(go())

    def test_every_language_table_has_both(self):
        ns = _load()
        for t in ("TOOL_ASK", "TOOL_LATE_Q", "TOOL_TELL"): self.assertEqual(set(ns[t]), {"zh", "en"})
        for t in ns["TOOL_LATE_Q"].values(): self.assertEqual(t.count("%s"), 2)


if __name__ == "__main__": unittest.main()

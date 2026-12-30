"""TOOL_FIRST=1: a tool call leaves the engine only after its announcement ("Let me check.") has opened a response. No model: a stand-in for the thinker's stream.
Run: python3 -m pytest -q v2/tests"""
import asyncio, json, os, unittest

GW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "gateway.py")


def _load():
    s = open(GW, encoding="utf-8").read(); ns = {"__file__": os.path.abspath(GW), "__name__": "gateway_under_test"}
    exec(compile(s[:s.rindex("web.run_app(")], GW, "exec"), ns); return ns

CALL = "I need the forecast.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"


class _Resp:
    def __init__(self, text): self.content = self._lines(text)
    async def _lines(self, text):
        yield ("data: " + json.dumps({"choices": [{"delta": {"content": text}}]})).encode(); yield b"data: [DONE]"
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False


class _Http:
    def __init__(self): self.n = 0
    def post(self, *a, **k): self.n += 1; return _Resp(CALL if self.n == 1 else "It rains.</think>Rain in Oslo.")


class ToolFirst(unittest.TestCase):
    def run_one(self, announce):
        ns = _load(); sent = []; seen = []
        async def go():
            async def emit(e): sent.append(e["type"]); seen.append(st.get("said_line"))
            st = dict(text="", ntok=0, done=False, closed=False, cut=False, base="", calls=[], tool_msgs=[], pending={}, open_calls={}, silent=set(), says={}, reuse={}, emit=emit, emit_std=True,
                      tools=ns["norm_tools"]([{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]), lang="en", announce=asyncio.Event() if announce else None)
            t = asyncio.create_task(ns["thinker_tools"](_Http(), [], "", st))
            for _ in range(20): await asyncio.sleep(0.01)
            early = list(sent)
            if announce:
                self.assertTrue(st.get("calling")); self.assertEqual(st["calls"], []); st["said_line"] = True; st["announce"].set(); await asyncio.sleep(0.05)
            st["pending"][st["calls"][0]["call_id"]].set_result("rain"); await asyncio.wait_for(t, 5); return early, st
        return asyncio.run(go()), sent, seen

    def test_the_call_waits_for_its_line(self):
        (early, st), sent, seen = self.run_one(True)
        self.assertEqual(early, []); self.assertIn("response.function_call_arguments.done", sent); self.assertTrue(all(seen)); self.assertIn("rain", st["text"])

    def test_without_it_the_call_goes_out_at_once(self):
        (early, _), _, _ = self.run_one(False)
        self.assertIn("tool_call", early)


class SameCallTwice(unittest.TestCase):
    """the same tool with the same arguments, in replies that follow each other"""
    def replies(self, steps):
        """steps: (city, what becomes of the reply: "completed" or "cut"); returns the cities really asked of the client"""
        ns = _load(); asked = []; reuse = {}; pending = {}
        async def go():
            for city, end in steps:
                class Http:
                    n = 0
                    def post(s, *a, **k): s.n += 1; return _Resp(CALL.replace("Oslo", city) if s.n == 1 else "It rains.</think>Rain.")
                async def emit(e):
                    if e["type"] == "tool_call": asked.append(e["arguments"]["city"]); pending[e["call_id"]].set_result("rain")
                st = dict(text="", ntok=0, done=False, closed=False, cut=False, base="", calls=[], tool_msgs=[], pending=pending, open_calls={}, silent=set(), says={}, reuse=reuse, emit=emit, emit_std=False,
                          tools=ns["norm_tools"]([{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]), lang="en")
                await asyncio.wait_for(ns["thinker_tools"](Http(), [], "", st), 5); self.assertIn("rain", st["text"])
                if end == "completed": ns["drop_used_calls"](reuse, st, completed=True)
        asyncio.run(go()); return asked

    def test_asked_again_after_a_full_answer(self): self.assertEqual(self.replies([("Oslo", "completed"), ("Oslo", "completed")]), ["Oslo", "Oslo"])
    def test_a_cut_reply_does_not_call_twice(self): self.assertEqual(self.replies([("Oslo", "cut"), ("Oslo", "completed")]), ["Oslo"])
    def test_something_else_in_between(self): self.assertEqual(self.replies([("Oslo", "cut"), ("Rome", "cut"), ("Oslo", "completed")]), ["Oslo", "Rome", "Oslo"])


class QuickLetter(unittest.TestCase):
    """TOOL_QUICK: one letter decides how the reply opens"""
    TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Forecast for a city", "parameters": {"type": "object", "properties": {}}}}]
    def ask(self, top, hist=(), sysp="", a64="UklGRg=="):
        ns = _load(); seen = []
        async def post(s, body): seen.append(body); return {"choices": [{"message": {"content": "x"}, "logprobs": {"content": [{"top_logprobs": [{"token": k, "logprob": v} for k, v in top.items()]}]}}]}
        ns["post"] = post
        return asyncio.run(ns["tool_letter"](None, list(hist), a64, self.TOOLS, sysp)), seen[0]

    def test_the_most_likely_letter(self):
        self.assertEqual(self.ask({"B": -0.1, "A": -3.0})[0], "B"); self.assertEqual(self.ask({"C": -0.2})[0], "C")

    def test_no_clear_letter_waits_for_the_thought(self): self.assertEqual(self.ask({"Sure": -0.1, "A": -4.0})[0], "?")

    def test_it_knows_the_tools_the_instructions_and_the_conversation(self):
        body = self.ask({"A": -0.1}, [{"user": "UklGRg==", "text": "Rain in Shanghai tomorrow."}], "Breakfast ends at ten.")[1]
        self.assertIn("get_weather: Forecast for a city", body["messages"][0]["content"]); self.assertIn("Breakfast ends at ten.", body["messages"][0]["content"])
        user = body["messages"][1]["content"]; self.assertIn("Rain in Shanghai", user[0]["text"]); self.assertEqual(sum(p["type"] == "audio_url" for p in user), 1); self.assertIn("Options:", user[-1]["text"])

    def test_every_language_table_has_both(self):
        ns = _load()
        for t in ("TOOL_START", "TOOL_NOTE", "TOOL_NONE"): self.assertEqual(set(ns[t]), {"zh", "en"})


if __name__ == "__main__": unittest.main()

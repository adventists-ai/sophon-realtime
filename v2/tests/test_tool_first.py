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


if __name__ == "__main__": unittest.main()

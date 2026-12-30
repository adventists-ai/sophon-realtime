"""Per-session engine options and raw chat (engine_opts / raw_body in v2/engine/gateway.py).
Run: python3 -m unittest v2.tests.test_session_opts   (no other imports needed)
"""
import os, unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _load():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("OPT_NUM = {")
    j = s.index("LSTRIP = re.compile(", i)
    ns = {"E": lambda k, d: os.environ.get(k, d)}
    exec(s[i:j], ns)
    return ns


NS = _load()


class EngineOpts(unittest.TestCase):
    f = staticmethod(NS["engine_opts"])

    def test_empty_keeps_env(self):
        self.assertEqual(self.f({}), {})
        self.assertEqual(self.f(None, {"twait": 1.0}), {"twait": 1.0})

    def test_values_and_clamps(self):
        o = self.f({"long_hold": 0, "look_thr": 3, "twait": 1.2, "fallback": 0.1, "vad_k": 99, "direct_tools": ["answer_confirmation", "stop_task", 3, " "],
                    "fill_once": True, "dedupe": False, "tool_first": False})
        self.assertIs(o["tool_first"], False)
        self.assertEqual(o["long_hold"], 0.0)
        self.assertEqual(o["twait"], 1.2)
        self.assertEqual(o["look_thr"], 1.0)
        self.assertEqual(o["fallback"], 0.5)
        self.assertEqual(o["vad_k"], 8.0)
        self.assertEqual(o["direct_tools"], {"answer_confirmation", "stop_task"})
        self.assertIs(o["fill_once"], True)
        self.assertIs(o["dedupe"], False)

    def test_bad_values_ignored(self):
        o = self.f({"long_hold": "0", "twait": True, "fallback": float("nan"), "meta_cut": 1, "direct_tools": "x", "unknown": 5})
        self.assertEqual(o, {})

    def test_backchannel_only_where_the_operator_allows_it(self):
        self.assertFalse(NS["BC_SESSION_OPT"])
        self.assertEqual(self.f({"backchannel": True}), {})
        self.assertEqual(self.f({"backchannel": False}), {"backchannel": False})   # a session may always turn them off
        old = os.environ.get("BC_SESSION_OPT"); os.environ["BC_SESSION_OPT"] = "1"
        try: f = _load()["engine_opts"]
        finally:
            if old is None: del os.environ["BC_SESSION_OPT"]
            else: os.environ["BC_SESSION_OPT"] = old
        self.assertEqual(f({"backchannel": True}), {"backchannel": True})
        self.assertEqual(f({"backchannel": False}), {"backchannel": False})

    def test_update_merges(self):
        o = self.f({"twait": 2}, {"long_hold": 0.0})
        self.assertEqual(o, {"long_hold": 0.0, "twait": 2.0})


class RawBody(unittest.TestCase):
    f = staticmethod(NS["raw_body"])
    M = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA"}}]}]

    def test_not_raw(self):
        self.assertIsNone(self.f({"model": "sophon-realtime-v2", "messages": self.M}, "sophon-thinker"))

    def test_by_model_name(self):
        b = self.f({"model": "sophon-v2-executor", "messages": self.M, "max_tokens": 300, "temperature": 0, "modalities": ["text"], "tools": []}, "sophon-thinker")
        self.assertEqual(b["model"], "sophon-thinker")
        self.assertEqual(b["messages"], self.M)
        self.assertEqual(b["max_tokens"], 300)
        self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("modalities", b)
        self.assertNotIn("tools", b)

    def test_flag_and_limits(self):
        b = self.f({"raw": True, "messages": self.M, "max_completion_tokens": 10 ** 6, "chat_template_kwargs": {"enable_thinking": True}}, "t")
        self.assertEqual(b["max_tokens"], NS["RAW_MAX"])
        self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIsNotNone(self.f({"extra_body": {"raw": True}, "messages": self.M}, "t"))

    def test_no_messages(self):
        self.assertIsNone(self.f({"model": "sophon-v2-executor", "messages": []}, "t"))


if __name__ == "__main__":
    unittest.main()

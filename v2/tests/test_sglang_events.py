"""SGLang-Omni /v1/realtime client events in the v2 engine's own form (sglang_event in v2/engine/gateway.py), so one client
(SGLive) runs on both. Run: python3 -m unittest v2.tests.test_sglang_events   (no other imports needed)
"""
import os, unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _load():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("SGLANG_TYPES = {")
    j = s.index("def img_url(", i)
    ns = {}
    exec(s[i:j], ns)
    return ns["sglang_event"]


f = _load()


class SGLangEvents(unittest.TestCase):
    def test_silent_tools_are_an_engine_option(self):
        src = open(SRC, encoding="utf-8").read()
        ns = {"E": lambda k, d: os.environ.get(k, d)}
        exec(src[src.index("OPT_NUM = {"):src.index("LSTRIP = re.compile(")], ns)
        o = ns["engine_opts"]({"silent_tools": ["computer_task", " ", 3], "direct_tools": ["stop_task"]})
        self.assertEqual((o["silent_tools"], o["direct_tools"]), ({"computer_task"}, {"stop_task"}))

    def test_renamed_events(self):
        self.assertEqual(f({"type": "sglang.say", "event_id": "e", "text": "Sent."}), {"type": "session.say", "event_id": "e", "text": "Sent."})
        self.assertEqual(f({"type": "sglang.note", "text": "clicked"})["type"], "session.note")
        e = f({"type": "sglang.input_image.append", "image": "AAAA", "sglang": {"t_ms": 10.0}})
        self.assertEqual((e["type"], e["image"]), ("input_image_buffer.append", "AAAA"))

    def test_session_sglang_is_extra_body(self):
        e = f({"type": "session.update", "session": {"type": "realtime", "instructions": "x",
              "sglang": {"engine": {"direct_tools": ["stop_task"]}, "voice": "v_a", "max_slice_nums": 1}}})
        self.assertEqual(e["session"]["extra_body"], {"engine": {"direct_tools": ["stop_task"]}, "voice": "v_a"})
        self.assertNotIn("sglang", e["session"])
        self.assertEqual(e["session"]["instructions"], "x")
        # extra_body wins when both are set
        e = f({"type": "session.update", "session": {"extra_body": {"voice": "v_b"}, "sglang": {"voice": "v_a"}}})
        self.assertEqual(e["session"]["extra_body"]["voice"], "v_b")

    def test_call_output_say_and_speak(self):
        e = f({"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "c", "output": "ok",
              "sglang": {"say": "Sent.", "speak": True}}})
        self.assertEqual(e["item"], {"type": "function_call_output", "call_id": "c", "output": "ok", "say": "Sent."})
        e = f({"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "c", "output": "ok",
              "sglang": {"say": None, "speak": False}}})
        self.assertIs(e["item"]["speak"], False)
        self.assertNotIn("say", e["item"])

    def test_others_unchanged(self):
        for e in ({"type": "session.say", "text": "x"}, {"type": "input_audio_buffer.append", "audio": "", "sglang": {"seq": 1}},
                  {"type": "session.update", "session": {"extra_body": {"language": "zh"}}}):
            self.assertEqual(f(e), e)


if __name__ == "__main__":
    unittest.main()

"""Tool-call text is never spoken (tool_mark in v2/engine/gateway.py).
Run: python3 -m unittest v2.tests.test_tool_mark   (no other imports needed)
"""
import os, re, unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _tool_mark():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("def tool_mark(")
    j = s.index("TOOLNEG = re.compile(", i)
    ns = {"re": re}
    exec(s[i:j], ns)
    return ns["tool_mark"]


TOOLS = [{"type": "function", "name": "computer_task"}, {"type": "function", "function": {"name": "answer_confirmation"}}]


class ToolMark(unittest.TestCase):
    mark = staticmethod(_tool_mark())

    def test_markup(self):
        t = "I'll fill out the form now. <tool_call>"
        self.assertEqual(self.mark(t, TOOLS), t.index("<"))
        self.assertEqual(self.mark("<function=computer_task>", TOOLS), 0)
        self.assertEqual(self.mark("< parameter name=x", TOOLS), 0)

    def test_call_as_text(self):
        self.assertEqual(self.mark("OK. answer_confirmation(approve=True)", TOOLS), 4)
        self.assertEqual(self.mark("(approve=True)", TOOLS), 0)   # the second half of a split call
        self.assertEqual(self.mark("[called computer_task(", TOOLS), 0)
        self.assertEqual(self.mark("Sure [called x", TOOLS), 5)

    def test_ordinary_speech(self):
        for t in ("Sure, I will do it.", "好的，我来在百科里搜索 SGLang。", "The form (with your name) is done.", "( I think) yes", "2 < 3"):
            self.assertIsNone(self.mark(t, TOOLS), t)

    def test_tools_named_with_ordinary_words(self):
        tools = [{"type": "function", "name": n} for n in ("search", "type", "open", "open_app")]
        self.assertIsNone(self.mark("Let me search that for you.", tools))
        self.assertIsNone(self.mark("I'll type it in now.", tools))
        self.assertIsNone(self.mark("Opening the page now.", tools))
        self.assertIsNone(self.mark("I'm opening it.", tools))
        self.assertEqual(self.mark("Sure, open_app(name='x')", tools), 6)
        self.assertEqual(self.mark("OK, search (query='x')", tools), 4)
        self.assertEqual(self.mark("Done. getWeather", [{"name": "getWeather"}]), 6)   # camelCase: never an ordinary word

    def test_no_tools(self):
        self.assertIsNone(self.mark("<tool_call>", []))


if __name__ == "__main__":
    unittest.main()

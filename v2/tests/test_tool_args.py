"""Tool-call arguments follow the declared schema types (fit_args in v2/engine/gateway.py).
Run: python3 -m unittest v2.tests.test_tool_args   (no other imports needed)
"""
import os, unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _fit_args():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("def fit_args(")
    j = s.index("\ndef ", i + 1)
    ns = {}
    exec(s[i:j], ns)
    return ns["fit_args"]


TOOLS = [{"type": "function", "function": {"name": "find_user_id_by_name_zip", "parameters": {"type": "object", "properties": {
    "first_name": {"type": "string"}, "last_name": {"type": "string"}, "zip": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "return_items", "parameters": {"type": "object", "properties": {
             "item_ids": {"type": "array", "items": {"type": "string"}}, "count": {"type": "integer"}}}}}]


class ToolArgs(unittest.TestCase):
    fit = staticmethod(_fit_args())

    def test_number_to_string(self):
        c = self.fit({"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Yusuf", "last_name": "Rossi", "zip": 19122}}, TOOLS)
        self.assertEqual(c["arguments"]["zip"], "19122")
        c = self.fit({"name": "find_user_id_by_name_zip", "arguments": {"zip": 19122.0}}, TOOLS)
        self.assertEqual(c["arguments"]["zip"], "19122")

    def test_array_items_and_other_types_kept(self):
        c = self.fit({"name": "return_items", "arguments": {"item_ids": [4602305039, "4202497723"], "count": 2}}, TOOLS)
        self.assertEqual(c["arguments"], {"item_ids": ["4602305039", "4202497723"], "count": 2})

    def test_boolean_strings(self):
        T = [{"type": "function", "function": {"name": "toggle_data", "parameters": {"properties": {"enabled": {"type": "boolean"}}}}}]
        self.assertIs(self.fit({"name": "toggle_data", "arguments": {"enabled": "True"}}, T)["arguments"]["enabled"], True)
        self.assertIs(self.fit({"name": "toggle_data", "arguments": {"enabled": "false"}}, T)["arguments"]["enabled"], False)

    def test_unknown_tool_or_no_tools_unchanged(self):
        a = {"zip": 19122, "flag": True}
        self.assertEqual(self.fit({"name": "other", "arguments": dict(a)}, TOOLS)["arguments"], a)
        self.assertEqual(self.fit({"name": "find_user_id_by_name_zip", "arguments": dict(a)}, None)["arguments"], a)


if __name__ == "__main__":
    unittest.main()

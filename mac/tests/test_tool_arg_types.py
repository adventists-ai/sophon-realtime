"""Tool-call arguments on the Mac engine follow the declared schema types (parse_tool_calls with the session's tools), with the
rules of the GPU gateway's argument typing proposed upstream in PR #56, plus guards for number text. The thinker writes JSON
arguments, so a zip code can come as the number 19122 although the parameter is a string, and a boolean as the text "True".
Run from the repository root: python3 -m unittest discover -s mac/tests -q"""
import json, os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools import normalize_tools, parse_tool_calls

TOOLS = normalize_tools([
    {"type": "function", "name": "find_user_id_by_name_zip", "parameters": {"type": "object", "properties": {
        "first_name": {"type": "string"}, "last_name": {"type": "string"}, "zip": {"type": "string"}}}},
    {"type": "function", "function": {"name": "return_items", "parameters": {"type": "object", "properties": {
        "item_ids": {"type": "array", "items": {"type": "string"}}, "count": {"type": "integer"}}}}},
    {"type": "function", "name": "toggle_data", "parameters": {"type": "object", "properties": {"enabled": {"type": "boolean"}}}},
    {"type": "function", "name": "ship", "parameters": {"type": "object", "properties": {
        "address": {"type": "object", "properties": {"zip": {"type": "string"}, "floor": {"type": "integer"}}}}}},
    {"type": "function", "name": "set_limit", "parameters": {"type": "object", "properties": {
        "count": {"type": "integer"}, "amount": {"type": "number"}}}},
])


def args(name, a, tools=TOOLS):
    text = "<tool_call>" + json.dumps({"name": name, "arguments": a}) + "</tool_call>"
    return parse_tool_calls(text, tools)[0]["arguments"]


class ArgTypes(unittest.TestCase):
    def test_a_number_for_a_string_parameter_becomes_its_digits(self):
        self.assertEqual(args("find_user_id_by_name_zip", {"first_name": "Yusuf", "last_name": "Rossi", "zip": 19122}),
                         {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"})
        self.assertEqual(args("find_user_id_by_name_zip", {"zip": 19122.0}), {"zip": "19122"})
        self.assertEqual(args("find_user_id_by_name_zip", {"zip": 12.5}), {"zip": "12.5"})

    def test_string_array_items_and_other_types_kept(self):
        self.assertEqual(args("return_items", {"item_ids": [4602305039, "4202497723"], "count": 2}),
                         {"item_ids": ["4602305039", "4202497723"], "count": 2})

    def test_boolean_text_in_any_case(self):
        for text, want in (("True", True), ("false", False), (" TRUE ", True)):
            with self.subTest(text=text):
                self.assertIs(args("toggle_data", {"enabled": text})["enabled"], want)
        self.assertEqual(args("toggle_data", {"enabled": "yes"}), {"enabled": "yes"})   # not a boolean word: left as written

    def test_integer_and_number_text(self):
        a = args("set_limit", {"count": "2", "amount": "19.5"})
        self.assertEqual(a, {"count": 2, "amount": 19.5}); self.assertIs(type(a["count"]), int)
        self.assertEqual(args("set_limit", {"count": "2.5", "amount": "lots"}), {"count": "2.5", "amount": "lots"})
        self.assertIs(args("set_limit", {"count": True})["count"], True)                   # a boolean is not turned into a number

    def test_nested_object_properties(self):
        self.assertEqual(args("ship", {"address": {"zip": 1234, "floor": "4"}}), {"address": {"zip": "1234", "floor": 4}})

    def test_undeclared_parameter_tool_or_no_tools_unchanged(self):
        a = {"zip": 19122, "flag": True}
        self.assertEqual(args("find_user_id_by_name_zip", {"zip": 19122, "extra": 7})["extra"], 7)
        self.assertEqual(args("other", dict(a)), a)
        self.assertEqual(args("find_user_id_by_name_zip", dict(a), tools=None), a)
        self.assertEqual(parse_tool_calls('<tool_call>{"name": "find_user_id_by_name_zip", "arguments": {"zip": 19122}}</tool_call>')[0]["arguments"],
                         {"zip": 19122})                                                   # without tools: as before


class NumberText(unittest.TestCase):
    def test_infinity_stays_text(self):
        for t in ("1e999", "-1e999", "1E400"):
            out = args("set_limit", {"amount": t})
            self.assertEqual(out, {"amount": t}, t)
            json.dumps(out, allow_nan=False)                     # the call stays valid JSON on the wire
        self.assertEqual(args("set_limit", {"amount": "1e300"}), {"amount": 1e300})

    def test_only_ascii_digits(self):
        for t in ("٣٤", "３４", "٣.٥"):
            self.assertEqual(args("set_limit", {"count": t, "amount": t}), {"count": t, "amount": t}, t)

    def test_nineteen_digits_or_more_stay_as_written(self):
        t = "12345678901234567890"
        self.assertEqual(args("set_limit", {"count": t, "amount": t}), {"count": t, "amount": t})
        t18 = "123456789012345678"
        self.assertEqual(args("set_limit", {"count": t18, "amount": t18}), {"count": 123456789012345678, "amount": 123456789012345678})
        self.assertEqual(args("set_limit", {"amount": "1234567890.1234567890"}), {"amount": "1234567890.1234567890"})
        self.assertEqual(args("set_limit", {"amount": "12.5"}), {"amount": 12.5})


if __name__ == "__main__":
    unittest.main()

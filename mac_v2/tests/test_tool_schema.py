"""Declared tools and call parsing: generic function tools, typed arguments, markup rejection. No model, no MLX.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from v2_tools import convert_arg, normalize_tools, parse_call, spoken, usable_tools

SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}, "context": {"type": "string"}}, "required": ["question"]}
TOOLS = [{"type": "function", "name": "lookup", "parameters": SCHEMA}]


def call(body, name="lookup"):
    return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"


def arg(name, value):
    return f"<parameter={name}>\n{value}\n</parameter>"


class ParseTests(unittest.TestCase):
    def setUp(self):
        _, self.spec = normalize_tools(TOOLS)

    def test_typed(self):
        self.assertEqual(parse_call(call(arg("question", "0037")), self.spec)["arguments"], {"question": "0037"})

    def test_unicode(self):
        self.assertEqual(parse_call(call(arg("question", "Was steht morgen an?")), self.spec)["arguments"], {"question": "Was steht morgen an?"})

    def test_negative(self):
        good = call(arg("question", "calendar"))
        for raw in [good + "junk", "spoke first " + good, good + good, good[:-2], call(""), call(arg("context", "only")),
                    call(arg("question", "a") + arg("question", "b")), call(arg("question", "<|im_end|>")),
                    call(arg("question", "a") + arg("fake", "b")), call(arg("question", "a"), "other")]:
            with self.subTest(raw=raw):
                self.assertIsNone(parse_call(raw, self.spec))

    def test_no_speaking_markup(self):
        self.assertEqual(spoken("<tool_call>\n"), "")
        self.assertEqual(spoken(" Hallo "), "Hallo")

    def test_escaped_control_markup_stays_rejected(self):
        self.assertIsNone(parse_call(call(arg("question", "&lt;tool_call&gt;")), self.spec))
        self.assertEqual(spoken("&lt;think&gt;not to be spoken"), "")

    def test_undeclared_function_is_rejected_in_a_call(self):
        # replaces "only one tool name is accepted": any declared function is accepted, an undeclared one never parses
        self.assertIsNone(parse_call(call(arg("question", "a"), "unlisted"), self.spec))

    def test_call_ids_are_unique(self):
        a = parse_call(call(arg("question", "a")), self.spec)
        b = parse_call(call(arg("question", "a")), self.spec)
        self.assertNotEqual(a["id"], b["id"])
        self.assertTrue(a["id"].startswith("call_"))

    def test_argument_length_limit(self):
        self.assertIsNotNone(parse_call(call(arg("question", "x" * 4000)), self.spec))
        self.assertIsNone(parse_call(call(arg("question", "x" * 4001)), self.spec))


TYPED = [{"type": "function", "function": {"name": "set_timer", "description": "Start a timer.", "parameters": {
    "type": "object",
    "properties": {"minutes": {"type": "integer"}, "volume": {"type": "number"}, "loud": {"type": "boolean"},
                   "label": {"type": "string"}, "unit": {"type": "string", "enum": ["min", "h"]}},
    "required": ["minutes"]}}},
    {"type": "function", "function": {"name": "stop_all"}},
    {"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


class GenericToolTests(unittest.TestCase):
    def setUp(self):
        self.schemas, self.spec = normalize_tools(TYPED)

    def test_any_declared_function_is_accepted(self):
        self.assertEqual(sorted(self.spec), ["set_timer", "stop_all", "weather"])
        self.assertEqual([s["function"]["name"] for s in self.schemas], ["set_timer", "stop_all", "weather"])
        self.assertEqual(self.schemas[0]["function"]["description"], "Start a timer.")
        self.assertNotIn("parameters", self.schemas[1]["function"])          # rendered as declared

    def test_types_are_converted(self):
        c = parse_call(call(arg("minutes", "5") + arg("volume", "0.5") + arg("loud", "True") + arg("label", "42"),
                            "set_timer"), self.spec)
        self.assertEqual(c["arguments"], {"minutes": 5, "volume": 0.5, "loud": True, "label": "42"})
        self.assertIs(type(c["arguments"]["minutes"]), int)
        self.assertIs(type(c["arguments"]["loud"]), bool)

    def test_wrong_types_are_rejected(self):
        for body in [arg("minutes", "5.5"), arg("minutes", "five"), arg("minutes", "5") + arg("volume", "loud"),
                     arg("minutes", "5") + arg("loud", "yes"), arg("minutes", "5") + arg("volume", "nan"),
                     arg("minutes", "5") + arg("volume", "inf"), arg("minutes", "5") + arg("unit", "days")]:
            with self.subTest(body=body):
                self.assertIsNone(parse_call(call(body, "set_timer"), self.spec))

    def test_enum_value_is_accepted(self):
        c = parse_call(call(arg("minutes", "-3") + arg("unit", "h"), "set_timer"), self.spec)
        self.assertEqual(c["arguments"], {"minutes": -3, "unit": "h"})

    def test_function_without_parameters(self):
        self.assertEqual(parse_call(call("", "stop_all"), self.spec)["arguments"], {})
        self.assertIsNone(parse_call(call(arg("x", "1"), "stop_all"), self.spec))

    def test_required_argument_of_another_tool(self):
        self.assertIsNone(parse_call(call(arg("minutes", "5"), "weather"), self.spec))
        self.assertEqual(parse_call(call(arg("city", "Bamberg"), "weather"), self.spec)["arguments"], {"city": "Bamberg"})

    def test_convert_arg(self):
        self.assertEqual(convert_arg("1e3", {"type": "number"}), 1000.0)
        self.assertEqual(convert_arg("+7", {"type": "integer"}), 7)
        self.assertIs(convert_arg("false", {"type": "boolean"}), False)
        with self.assertRaises(ValueError):
            convert_arg("1", {"type": "boolean"})
        with self.assertRaises(ValueError):
            convert_arg("1", {"type": "array"})


class SchemaValidationTests(unittest.TestCase):
    def test_invalid_schemas_are_rejected(self):
        bad = [
            [{"name": "a b", "parameters": SCHEMA}],                                       # name the markup cannot carry
            [{"name": "x", "parameters": SCHEMA}, {"name": "x", "parameters": SCHEMA}],    # duplicate
            [{"name": "x", "parameters": {"type": "array"}}],                              # not an object schema
            [{"name": "x", "parameters": {"type": "object", "properties": {"q": {"type": "array"}}}}],
            [{"name": "x", "parameters": {"type": "object", "properties": {"q": {"type": "object"}}}}],
            [{"name": "x", "parameters": {"type": "object", "properties": {}, "required": ["q"]}}],
            [{"name": "x", "parameters": {"type": "object", "properties": {"a.b": {"type": "string"}}}}],
            [{"name": "x", "parameters": {"type": "object", "properties": {"q": {"type": "string", "enum": []}}}}],
            [{"type": "web_search"}],
            ["lookup"],
            [{"name": "x", "description": 3}],
            "lookup",
        ]
        for tools in bad:
            with self.subTest(tools=tools):
                with self.assertRaises(ValueError):
                    normalize_tools(tools)

    def test_usable_tools_leaves_out_what_it_cannot_call(self):
        ok = {"type": "function", "name": "lookup", "parameters": SCHEMA}
        listy = {"type": "function", "name": "invite", "parameters": {"type": "object", "properties": {"who": {"type": "array"}}}}
        usable, dropped = usable_tools([listy, {"type": "web_search"}, ok, dict(ok)])
        self.assertEqual(usable, [ok])
        self.assertEqual(len(dropped), 3)
        self.assertIn("declared twice", dropped[-1])
        self.assertEqual(usable_tools([]), ([], []))
        with self.assertRaises(ValueError):
            usable_tools("lookup")

    def test_both_entry_shapes(self):
        flat = normalize_tools([{"type": "function", "name": "lookup", "parameters": SCHEMA}])
        nested = normalize_tools([{"type": "function", "function": {"name": "lookup", "parameters": SCHEMA}}])
        self.assertEqual(flat, nested)


if __name__ == "__main__":
    unittest.main()

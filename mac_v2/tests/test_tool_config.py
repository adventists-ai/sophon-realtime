"""The tool path's settings (tool_config.ToolConfig) and its fixed replies (v2_tools.REPLIES). Standard library only.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tool_config import ToolConfig
from v2_tools import REPLIES, reply_text


class ReplyTests(unittest.TestCase):
    def test_timeout_and_fallback_in_en_de_zh(self):
        for kind in ("timeout", "fallback"):
            self.assertEqual(set(REPLIES[kind]), {"en", "de", "zh"})
            self.assertEqual(len({reply_text(kind, lang) for lang in ("en", "de", "zh")}), 3)
            self.assertEqual(reply_text(kind, "fr"), reply_text(kind, "en"))      # unknown language: English

    def test_replies_name_no_product(self):
        for table in REPLIES.values():
            for text in table.values():
                self.assertNotIn("agent", text.lower())
                self.assertNotIn("tool", text.lower())


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        c = ToolConfig.from_env({})
        self.assertEqual(c, ToolConfig())
        self.assertEqual((c.call_p, c.call_force, c.cautious_call_force), (0.02, None, 0.2))
        self.assertFalse(c.think)
        self.assertFalse(c.tts_frame_cap)
        self.assertTrue(c.format_with_schema)
        self.assertIsNone(c.guide)

    def test_env_names(self):
        c = ToolConfig.from_env({"SOPHON_CALL_P": "0.05", "SOPHON_CALL_FORCE": "0.2", "SOPHON_FMT_SCHEMA": "0", "SOPHON_TTS_FRAME_CAP": "1"})
        self.assertEqual(c, ToolConfig(call_p=0.05, call_force=0.2, format_with_schema=False, tts_frame_cap=True))

    def test_flags_are_on_only_for_1(self):
        self.assertFalse(ToolConfig.from_env({"SOPHON_FMT_SCHEMA": "true"}).format_with_schema)
        self.assertFalse(ToolConfig.from_env({"SOPHON_TTS_FRAME_CAP": "yes"}).tts_frame_cap)
        self.assertEqual(ToolConfig.from_env({"SOPHON_CALL_P": " "}).call_p, 0.02)     # empty keeps the default

    def test_guide_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "guide.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write("Deployment guide.\n")
            self.assertEqual(ToolConfig.from_env({"SOPHON_TOOL_GUIDE_FILE": p}).guide, "Deployment guide.")

    def test_invalid_values_are_rejected(self):
        for kw in ({"call_p": 1.5}, {"call_force": -0.1}, {"cautious_call_force": 2}, {"decide_max_tokens": 0},
                   {"unanswered_ttl_s": -1}):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    ToolConfig(**kw)

    def test_config_is_immutable(self):
        with self.assertRaises(Exception):
            ToolConfig().call_p = 0.5


if __name__ == "__main__":
    unittest.main()

"""Speech of tool-path replies: word-level talker streaming, number spelling, language tag, end bound, pacing.
Offline (fake LM, fake talker, fake clock; no model). Two tests decode with a fake LM and need MLX for its logits.
Run from the repository root: python3 -m unittest discover -s mac_v2/tests -q"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import mlx.core  # noqa: F401
    NO_MLX = None
except ImportError as exc:                       # MLX is only installable on Apple silicon
    NO_MLX = "needs MLX for the fake model's logits: " + str(exc)
import math
import unittest

import numpy as np

from tool_speech import PlaybackClock, SpeechStream, stable_end
from tts_text import TTS_FRAME_CAP, clause_cut, frame_cap, max_frames, release_cap, spell
from v2_tools import ToolBrainMixin

FRAME = 1920   # one talker frame: 24 kHz / 12.5 Hz = 80 ms


class FakeTalker:
    """charstream.StreamTTS protocol: open/push/run/finish. One word = one text token, one step = one frame of audio;
    while open and out of text it pauses (no padding step), as StreamTTS does."""
    def __init__(self):
        self.opens, self.pushes, self.events = [], [], []
        self.open_ = False; self.closed = False; self.done = False; self.steps = 0
        self.text = ""; self.trail = []; self.lang = None; self.char_cap = None
        self.limit = None; self.forced = False; self.eos_step = None

    def open(self, lang=None, char_cap=None):
        self.opens.append((lang, char_cap)); self.events.append("open")
        self.lang = lang; self.char_cap = char_cap
        self.open_ = True; self.closed = False; self.done = False; self.steps = 0; self.text = ""; self.trail = []

    def push(self, text):
        assert self.open_, "push before open"
        self.pushes.append(text); self.events.append("push"); self.text += text; self.trail += text.split()

    def close(self):
        self.closed = True
        n = len(self.text.strip())
        self.limit = 12 * max(1, n) + 60
        if self.char_cap:
            self.limit = min(self.limit, int(math.ceil(self.char_cap[0] * max(1, n) + self.char_cap[1])))

    def run(self, ahead=None, target=None, max_steps=4000):
        for _ in range(max_steps):
            if not self.open_ or self.done:
                return
            if self.trail:
                self.trail.pop(0)
            elif self.closed:
                self.done = True; self.eos_step = self.steps; self.open_ = False
                return
            else:
                return
            self.steps += 1; self.events.append("step")
            yield np.zeros(FRAME, np.float32)

    def finish(self, ahead=None):
        if not self.open_:
            return
        self.close(); self.events.append("finish")
        yield from self.run(max_steps=10 ** 6)


class Clock:
    """frozen monotonic clock; tests move it by hand"""
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class SpeakBrain:
    tts_lang = "english"

    def __init__(self):
        self.spoken = []

    def speak_text(self, text, emit, cancelled, lang=None):
        self.spoken.append((text, lang)); emit(np.zeros(FRAME * 10, np.float32))
        return True


class FakeTok:
    def decode(self, ids): return "".join(chr(i) for i in ids)
    def encode(self, s, add_special_tokens=False): return [ord(c) for c in s]


class FakeLM(ToolBrainMixin):
    """Characters are tokens. The prompt ("PROMPT") is prefilled in one call; every single-token fwd is a decode step."""
    AUD = 1; EOS = {0}

    def __init__(self, reply):
        self.lm = object(); self.tok = FakeTok(); self.reply = reply; self.pos = 0
        self.tool_specs = {"consult": {"properties": {"question": {"type": "string"}}, "required": ["question"]}}
        self.tool_schemas = []

    def tpl(self, messages, **kw): return "PROMPT"
    def enc(self, s): return [ord(c) for c in s]
    def _fresh_cache(self, lm): return {"n": 0}
    def cp(self, c): return dict(c)

    def fwd(self, cache, ids, E=None):
        import mlx.core as mx
        if len(ids) == 1:
            self.pos += 1
        lg = np.zeros(0x3000, np.float32)
        lg[ord(self.reply[self.pos]) if self.pos < len(self.reply) else 0] = 1.0
        return mx.array(lg)


def make(brain=None, lang="english", lang_of=None, cancelled=lambda: False, clock=None, cap=True, stream_first=True):
    talker = FakeTalker(); emitted = []; texts = []
    sp = SpeechStream(brain or SpeakBrain(), emitted.append, cancelled, on_text=texts.append, lang=lang,
                      clock=PlaybackClock(now=clock or Clock()), lang_of=lang_of or (lambda text, default: default or lang),   # a fake that always decides
                      talker=lambda: talker, frame_cap=cap, stream_first=stream_first)
    return sp, talker, emitted, texts


def feed_chars(sp, body, complete=True):
    for i in range(1, len(body) + 1):
        sp.feed(body[:i])
    sp.end(body, complete)


class StreamingTests(unittest.TestCase):
    def test_stable_end_rules(self):
        self.assertEqual(stable_end("Your train", 0), 0)
        self.assertEqual(stable_end("Am 20. Dezember hast ", 0), len("Am 20. Dezember"))
        self.assertEqual(stable_end("Zug RE 4711 ", 0), len("Zug"))
        self.assertEqual(stable_end("look up <tool_call> x ", 0), len("look"))

    def test_word_level_pushing(self):
        body = "Your dentist check-up with Dr. Quillfeather is today at 10:30 AM. Anything else?"
        brain = SpeakBrain()
        sp, tk, emitted, texts = make(brain)
        feed_chars(sp, body)
        # a number group travels in one push with a whole word on each side, and English digits are spelled before the talker
        self.assertEqual(tk.pushes, ["Your dentist check-up", " with", " Dr.", " Quillfeather", " is", " today", " at ten thirty a.m."])
        self.assertEqual(tk.events[0], "open")
        self.assertIn("finish", tk.events)
        self.assertEqual(brain.spoken, [("Anything else?", "english")])     # later sentences: full-text speak_text
        self.assertEqual("".join(texts), body)                               # text deltas reproduce the reply
        self.assertTrue(emitted)

    def test_german_numbers_spelled_with_context(self):
        cases = [
            ("Dein Zug RE 4711 fährt um 07:42 Uhr ab. Gute Reise.", ["RE siebenundvierzig elf", "sieben Uhr zweiundvierzig"]),
            ("Am 20. Dezember hast du frei, schön.", ["Am zwanzigsten Dezember"]),
            ("Das kostet dich 12,50 € pro Monat. Passt das?", ["zwölf Euro fünfzig"]),
        ]
        for body, want in cases:
            with self.subTest(body=body):
                sp, tk, _, texts = make(lang="german")
                feed_chars(sp, body)
                for w in want:
                    self.assertTrue(any(w in p for p in tk.pushes), (w, tk.pushes))
                self.assertFalse(any(c.isdigit() for c in "".join(tk.pushes)), tk.pushes)
                self.assertEqual(tk.opens[0], ("german", TTS_FRAME_CAP["german"]))
                self.assertEqual("".join(texts), body)

    def test_language_tag_fixed_per_utterance(self):
        lang_of = lambda text, default: "german" if "Termin" in text else ("english" if "Okay" in text else default)
        brain = SpeakBrain()
        sp, tk, _, _ = make(brain, lang="english", lang_of=lang_of)
        feed_chars(sp, "Okay so here is your Termin at 10 o'clock now. Bis dann.")
        self.assertEqual(tk.opens, [("english", TTS_FRAME_CAP["english"])])   # opened once, tag from the first push
        self.assertEqual(tk.lang, "english")
        self.assertTrue(any("ten" in p for p in tk.pushes) and not any("zehn" in p for p in tk.pushes))   # English spelling, never German
        self.assertEqual(brain.spoken[-1][1], "german")                       # the next utterance takes its own tag

    def test_undecided_first_words_wait_for_a_decision(self):
        # an opening whose words decide no language ("In Tokio ist") waits for a deciding word before the talker opens
        lang_of = lambda text, default: "german" if "Termin" in text else default
        sp, tk, _, _ = make(lang="english", lang_of=lang_of)
        feed_chars(sp, "Okay so here is your Termin at 10 o'clock now. Bis dann.")
        self.assertEqual(tk.opens, [("german", TTS_FRAME_CAP["german"])])
        self.assertTrue(tk.pushes[0].startswith("Okay so here is your Termin"))
        self.assertFalse(any("ten" in p.split() for p in tk.pushes))       # spelled in the tag's language

    def test_undecided_after_decide_words_opens_with_the_default(self):
        sp, tk, _, _ = make(lang="german", lang_of=lambda text, default: default)
        feed_chars(sp, "Tokio Osaka Kyoto Nara Kobe Sapporo Sendai Fukuoka Nagoya Kagoshima Naha.")
        self.assertEqual(tk.opens[0][0], "german")
        self.assertEqual(len(tk.pushes[0].split()), 8)                       # opened at STREAM_DECIDE_WORDS

    def test_language_tag_from_first_push(self):
        sp, tk, _, _ = make(lang="english", lang_of=lambda text, default: "german" if "dein" in text else default)
        feed_chars(sp, "Ja, dein Termin ist morgen um 9 Uhr.")
        self.assertEqual(tk.opens[0][0], "german")
        self.assertTrue(any("neun Uhr" in p for p in tk.pushes), tk.pushes)

    @unittest.skipIf(NO_MLX, NO_MLX or "")
    def test_call_after_speech_stops_talker_no_dispatch(self):
        # once speech has started, a later call is not dispatched (no audio before calls)
        reply = ("Let me look that up for you right now\n<tool_call>\n<function=consult>\n<parameter=question>\n"
                 "What is on Friday?\n</parameter>\n</function>\n</tool_call>")
        b = FakeLM(reply)
        sp, tk, emitted, texts = make(b)
        call, answer, _ = b.decide_stream([], [], lambda: False, speech=sp)
        self.assertIsNone(call)
        self.assertTrue(sp.any)                                   # the lead-in had started
        self.assertTrue(sp.aborted); self.assertEqual(sp.log["aborted"], "call")
        self.assertFalse(tk.open_)
        self.assertNotIn("finish", tk.events)                     # the lead-in segment is never spoken out
        self.assertFalse(any("<" in p for p in tk.pushes))
        self.assertFalse(any("<" in t for t in texts))

    @unittest.skipIf(NO_MLX, NO_MLX or "")
    def test_cancel_stops_between_steps(self):
        state = {"n": 0, "cancel": False}
        cancelled = lambda: state["cancel"]
        b = FakeLM("One two three four five six seven eight nine ten eleven twelve. Thirteen fourteen.")
        sp, tk, emitted, _ = make(b, cancelled=cancelled)
        orig = sp._emit_clock
        def counting(a):
            orig(a); state["n"] += 1
            if state["n"] == 3:
                state["cancel"] = True
        sp._emit_clock = counting
        cache, lg, _ = b._prefill("PROMPT", [], cancelled, [])
        text, complete, mode = b._stream(cache, lg, cancelled, 400, speech=sp)
        self.assertFalse(complete)
        self.assertEqual(len(emitted), 3)
        self.assertTrue(sp.aborted); self.assertEqual(sp.log["aborted"], "cancelled")
        self.assertFalse(tk.open_)
        self.assertNotIn("finish", tk.events)

    def test_talker_paced_by_playback_clock(self):
        clk = Clock()
        sp, tk, emitted, _ = make(clock=clk)
        body = " ".join(["word"] * 60) + " "
        for i in range(1, len(body) + 1):
            sp.feed(body[:i])
        queued = sp.clock.ahead()
        self.assertLessEqual(queued, sp.target + 0.08 + 1e-9)     # never runs far ahead of playback
        self.assertGreater(len(tk.trail), 0)                       # text waiting: held back by the clock, not by text
        clk.t += queued - 0.1                                      # playback nearly drained
        sp.tick()
        self.assertGreaterEqual(sp.clock.ahead(), sp.low)         # refilled before the thinker's next step

    # ---- added with the config refactor
    def test_frame_cap_is_off_by_default(self):
        talker = FakeTalker()
        sp = SpeechStream(SpeakBrain(), lambda a: None, lambda: False, on_text=lambda d: None, lang="german",
                          clock=PlaybackClock(now=Clock()), lang_of=lambda text, default: default, talker=lambda: talker)
        feed_chars(sp, "Dein Termin ist morgen früh. Gut.")
        self.assertEqual(talker.opens, [("german", None)])

    def test_unstreamed_first_sentence_goes_through_full_text(self):
        body = "Hello there my friend. Bye now."
        brain = SpeakBrain()
        sp, tk, emitted, texts = make(brain, stream_first=False)
        feed_chars(sp, body)
        self.assertEqual(tk.opens, [])                                         # the talker is never opened
        self.assertEqual(brain.spoken, [("Hello there my friend.", "english"), ("Bye now.", "english")])
        self.assertEqual("".join(texts), body)
        self.assertTrue(emitted)


class TextTests(unittest.TestCase):
    def test_clause_cut_rules(self):
        self.assertEqual(clause_cut("Ja, du hast eine Mail.", 0), 0)
        self.assertEqual(clause_cut("Am 20. Dezember ist es so. Gut", 0), len("Am 20. Dezember ist es so."))

    def test_spell_dispatch(self):
        self.assertEqual(spell("um 07:42 Uhr", "german"), "um sieben Uhr zweiundvierzig")
        self.assertEqual(spell("7:42", "english"), "seven forty-two")
        self.assertEqual(spell("7:42", "chinese"), "7:42")                     # other languages pass unchanged

    def test_frame_cap_table_and_switch(self):
        self.assertEqual(frame_cap("german"), (1.4, 12))
        self.assertEqual(frame_cap("english"), (1.3, 12))
        self.assertIsNone(frame_cap("german", enabled=False))
        self.assertIsNone(frame_cap("chinese"))
        n = 55
        self.assertEqual(max_frames(n, "german"), release_cap(n))               # off: release bound only
        self.assertEqual(max_frames(n, "german", True), min(release_cap(n), int(1.4 * n + 12)))


if __name__ == "__main__":
    unittest.main()

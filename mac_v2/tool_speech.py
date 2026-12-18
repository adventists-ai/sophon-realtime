"""Speech of a tool-path reply while the thinker is still writing it.

One MLX thread. ToolBrainMixin._stream calls SpeechStream.feed(body) after every decoded token once the reply is
classified as speech. feed() pushes the words that are stable into a charstream.StreamTTS, takes the talker steps the
playback clock asks for, and returns so the thinker can take its next step. At the first sentence end the segment is
closed and spoken out (StreamTTS.finish). Later sentences go through the brain's speak_text as whole sentences.
With stream_first=False every sentence, the first included, goes through speak_text.

Stable boundary. A push ends at the end of a word w only when
  * the word after w is complete (whitespace after it), and
  * neither w nor that next word is numeric (has a digit, or is a bare '-', '–', '€', '%', '+', '/', ':').
So a number group always travels in one push together with one whole word of left context (am / der / RE / € / +) and
one whole word of right context (Uhr / Dezember / € / Euro / % / h / Minuten). That is all the context the number
spelling (tts_text.spell) looks at: the previous word for ordinal endings and dates, a letter code before digits, a
unit, currency or month after. Every span starts at whitespace (or at the start of the reply) and ends just before
whitespace, so each spelling rule sees the same characters as in the full text. Nothing at or after a '<' is ever
pushed (a tool call may be starting).

Language. The codec tag is chosen once, from the text of the first push (at least min_words words), with the sticky
default of the turn; it is passed to StreamTTS.open and not changed until that segment is closed. Each later full-text
sentence takes its own tag from the text so far.

End bound. StreamTTS.open(..., char_cap=frame cap or None); close() then uses min(release 12*chars+60, ceil(a*chars+b))
on the pushed text when the per-language cap is enabled (ToolConfig.tts_frame_cap); otherwise the release bound alone.
"""
import html
import logging
import re
import time

from tts_text import TTS_LOCK, clause_cut, completed_sentences, frame_cap, spell
from v2_tools import MARKUP, spoken

log = logging.getLogger("sophon.tts")

STREAM_TARGET_S = 1.2     # queued audio the talker aims for while the thinker writes
STREAM_LOW_S = 0.3        # below this the talker refills before the thinker's next step (starvation guard)
STREAM_BURST = 3          # talker steps per thinker step while between LOW and TARGET (one step = one 80 ms frame)
STREAM_MAX_BURST = 16     # hard bound per thinker step, so the thinker never stalls behind a long refill
STREAM_MIN_WORDS = 3      # words before the talker opens: enough for the language tag and a non-trivial first push
STREAM_DECIDE_WORDS = 8   # while the language of the first words is a tie, wait for up to this many words before opening

_WORD = re.compile(r"\S+")
_JOINER = re.compile(r"[–−+/:%€$£-]+")


def _numeric(word):
    """part of a number group: has a digit, or is a bare joiner or symbol between number parts"""
    return any(c.isdigit() for c in word) or bool(_JOINER.fullmatch(word))


def stable_end(text, start):
    """End of the longest prefix of text[start:] that may be pushed now (rule in the module doc), or `start` when nothing
    is stable yet. text[start] is whitespace (or start == 0), so every span starts and ends at a word boundary."""
    words, ends = [], []
    for m in _WORD.finditer(text, start):
        if "<" in m.group(0):
            break                                   # possible markup or tool call: nothing from here on
        if m.end() >= len(text) or not text[m.end()].isspace():
            break                                   # the word is still being written
        words.append(m.group(0))
        ends.append(m.end())
    best = start
    for i in range(len(words) - 1):
        if not _numeric(words[i]) and not _numeric(words[i + 1]):
            best = ends[i]
    return best


def rel_times(v, b0, k=""):
    """timing-log helper: monotonic stamps (t0, *_done, first_chunk, t_*) relative to b0, nested dicts included"""
    if isinstance(v, dict):
        return {kk: rel_times(vv, b0, kk) for kk, vv in v.items()}
    if isinstance(v, float) and (k in ("t0", "audio_done", "prefill_done", "decode_done", "first_chunk") or k.startswith("t_")):
        return round(v - b0, 3)
    return v


class PlaybackClock:
    """Where playback of the emitted audio ends, assuming the client plays audio as it arrives (loopback; a client jitter
    buffer is not modelled). ahead() = seconds still queued. underrun_s sums the gaps where the queue ran dry."""

    def __init__(self, sr=24000, now=time.monotonic):
        self.sr = sr
        self.now = now
        self.buf_end = None
        self.first = None
        self.underrun_s = 0.0

    def ahead(self):
        return max(0.0, self.buf_end - self.now()) if self.buf_end is not None else 0.0

    def wrap(self, emit):
        def timed(a):
            n = len(a)
            if not n:
                return
            t = self.now()
            if self.first is None:
                self.first = t
            elif t > self.buf_end:
                self.underrun_s += t - self.buf_end
            self.buf_end = max(t, self.buf_end or t) + n / self.sr
            emit(a)
        return timed


class SpeechStream:
    """Speech of one decode pass (decide or result) on the tool path. Protocol used by ToolBrainMixin._stream:
    feed(body) after every decoded token while the reply is speech, abort(reason) when it turns into a call or the turn is
    cancelled, end(body, complete) after the last token. Audio goes through emit (first-audio timing and response ids stay
    with the adapter), text deltas through on_text (raw text as written; the spelled form only goes to the talker).
    `talker` is a factory for a charstream.StreamTTS-like object (tests inject a fake). `frame_cap` enables the
    calibrated end bound for the streamed sentence; `stream_first=False` sends every sentence through full-text
    synthesis."""

    def __init__(self, brain, emit, cancelled, *, on_text, lang=None, clock=None, lang_of=None, talker=None,
                 frame_cap=False, stream_first=True,
                 target=STREAM_TARGET_S, low=STREAM_LOW_S, burst=STREAM_BURST, min_words=STREAM_MIN_WORDS,
                 decide_words=STREAM_DECIDE_WORDS):
        self.b = brain
        self.cancelled = cancelled
        self.on_text = on_text
        self.default_lang = lang or getattr(brain, "tts_lang", None) or "english"
        self.clock = clock or PlaybackClock()
        self._emit_clock = self.clock.wrap(emit)
        self.lang_of = lang_of
        self.talker = talker
        self.use_frame_cap = frame_cap
        self.target, self.low, self.burst, self.min_words = target, low, burst, min_words
        self.decide_words = decide_words
        self.st = None
        self.phase = "first" if stream_first else "rest"   # first: streamed into the talker; rest: whole sentences
        self.pushed = 0               # body chars handed to the talker (first sentence)
        self.sent = 0                 # body chars handed to speech in total
        self.lang = None
        self.any = False              # some text of this pass went to speech
        self.aborted = False
        self._first_audio = None
        self._u0 = None
        self.log = {"pushes": 0, "talker_steps": 0, "sentences_full_text": 0}

    # ------------------------------------------------------------------ helpers
    def _detect(self, text, default):
        f = self.lang_of
        if f is None:
            from lang_tag import tts_lang_of as f
        return f(text, default)

    def _new_talker(self):
        if self.talker is not None:
            return self.talker()
        from charstream import StreamTTS
        b = self.b
        if b.tts.sample_rate != 24000:
            raise RuntimeError(f"the talker runs at {b.tts.sample_rate} Hz, not 24000")
        # the CUDA release's talker settings: temperature 0.9, top-k 50, top-p 1.0, repetition 1.05 over every code-0 token of the
        # utterance; code predictor 0.9 / 50 / 1.0; the end token not before 2 frames; the release end bound, tightened at close()
        # by char_cap
        return StreamTTS(b.tts, b.voice, self.default_lang, temperature=0.9, top_k=50, top_p=1.0, rep=1.05, rep_whole=True,
                         sub_temperature=0.9, sub_top_k=50, sub_top_p=1.0, chunk_s=0.08, cap="release", min_new_tokens=2)

    def _open(self, text):
        lang = self._detect(text, self.default_lang)
        st = self._new_talker()
        st.open(lang=lang, char_cap=frame_cap(lang, self.use_frame_cap))     # the tag is fixed for this utterance
        self.st, self.lang = st, lang
        self._fe = self._emit
        self.log.update(lang=lang, open_words=len(text.split()), t_open=time.monotonic())
        log.debug("tts segment path=stream lang=%s default=%s voice=%s words=%d head=%r", lang, self.default_lang,
                 getattr(self.b, "voice", None), len(text.split()), text[:60])

    def _text(self, raw):
        d = html.unescape(raw)
        if not self.any:
            d = d.lstrip()
        if d:
            self.on_text(d)
            self.any = True

    def _emit(self, a):
        if self.cancelled() or not len(a):
            return
        self._emit_clock(a)
        if self._first_audio is None:
            self._first_audio = time.monotonic()
            self._u0 = self.clock.underrun_s
            self.log["t_first_audio"] = self._first_audio

    def _sentence_end(self, body, start):
        cut = clause_cut(body, start, first=False)
        if cut and body[cut:].lstrip()[:1] == "<":
            return 0          # markup follows: the reply may be turning into a call; wait until the mode is known
        return cut

    # ------------------------------------------------------------------ talker side
    def _push(self, body, e, hard=False):
        raw = body[self.pushed:e]
        if not raw.strip():
            return
        if "<" in raw or MARKUP.search(raw):
            self.abort("markup")
            return
        if self.st is None:
            head = html.unescape(body[:e]).strip()
            n = len(head.split())
            if not hard and n < self.min_words:
                return                                    # too little text for the tag and the first push: wait
            if not hard and n < self.decide_words and self._detect(head, None) is None:
                return                                    # the words so far don't say which language: a few more words
            self._open(head)
        self.pushed = e
        self._text(raw)
        txt = spell(html.unescape(raw), self.lang)        # whole number groups with their context (stable_end)
        if not self.log["pushes"]:
            txt = txt.lstrip()
            self.log["t_first_push"] = time.monotonic()
        self.st.push(txt)
        self.log["pushes"] += 1

    def _step(self):
        st = self.st
        before = st.steps
        for a in st.run(self.clock.ahead, self.target, max_steps=1):
            if self.cancelled():
                break
            self._fe(a)
        self.log["talker_steps"] += st.steps - before
        return st.steps != before

    def tick(self):
        """Talker steps between two thinker steps. Before the first audio: step through all pushed text (first-audio
        latency). After it: step while less than `target` is queued, at most `burst` steps, or up to STREAM_MAX_BURST while
        less than `low` is queued. The talker never steps on padding while the segment is open (StreamTTS pauses)."""
        st = self.st
        if st is None or self.aborted or not st.open_:
            return
        n = 0
        with TTS_LOCK:
            while n < STREAM_MAX_BURST and not self.cancelled():
                if self._first_audio is not None:
                    a = self.clock.ahead()
                    if a >= self.target or (n >= self.burst and a >= self.low):
                        break
                if not self._step():
                    break
                n += 1
        if self.cancelled():
            self.abort("cancelled")

    def _close_first(self, end):
        self.phase = "rest"
        self.sent = max(self.sent, self.pushed, end)
        st = self.st
        if st is None or self.aborted or not st.open_:
            return
        with TTS_LOCK:
            for a in st.finish(self.clock.ahead):
                if self.cancelled():
                    break
                self._fe(a)
        if self.cancelled():
            self.abort("cancelled")
            return
        self.log["eos"] = dict(lang=st.lang, chars=len(st.text.strip()), limit=st.limit, frames=st.eos_step,
                               forced=st.forced, steps=st.steps)
        log.debug("tts segment end path=stream lang=%s chars=%d digits_left=%d frames=%s", st.lang, len(st.text.strip()),
                  sum(c.isdigit() for c in st.text), st.eos_step)

    def _speak(self, chunk, so_far):
        if self.aborted or self.cancelled():
            return
        c = spoken(chunk)
        if not c:
            return
        lang = self._detect(so_far, self.lang or self.default_lang)
        self.lang = lang                                  # sticky for the next utterance
        self.on_text((" " if self.any else "") + c)
        self.any = True
        self.log["sentences_full_text"] += 1
        self.b.speak_text(c, self._emit, self.cancelled, lang=lang)

    # ------------------------------------------------------------------ protocol
    def feed(self, body):
        if self.aborted:
            return
        if self.cancelled():
            self.abort("cancelled")
            return
        if self.phase == "first":
            end = self._sentence_end(body, 0)
            if not end:
                e = stable_end(body, self.pushed)
                if e > self.pushed:
                    self._push(body, e)
                self.tick()
                return
            end = max(end, self.pushed)
            self._push(body, end, hard=True)
            self._close_first(end)
        while self.phase == "rest" and not self.aborted and not self.cancelled():
            cut = self._sentence_end(body, self.sent)
            if not cut:
                break
            self._speak(body[self.sent:cut], body[:cut])
            self.sent = cut

    def end(self, body, complete):
        if self.aborted:
            return
        if self.cancelled():
            self.abort("cancelled")
            return
        if self.phase == "first":
            # complete: the rest of the first sentence goes in whole. Budget cut: what was pushed ends at a word and is
            # closed (the talker still gets its end token); nothing pushed -> only complete sentences are spoken below.
            stop = len(body.rstrip()) if complete else self.pushed
            if stop > self.pushed:
                self._push(body, stop, hard=True)
            self._close_first(stop)
        self.feed(body)
        if self.phase != "rest" or self.aborted:
            return
        tail = body[self.sent:] if complete else completed_sentences(body[self.sent:])
        if tail.strip():
            self._speak(tail, body)
            self.sent = len(body)

    def abort(self, reason="call"):
        """Stop at once: no further talker step, nothing still inside the talker is emitted, the segment is not finished.
        Audio already emitted stays with the client."""
        if self.aborted:
            return
        self.aborted = True
        self.log["aborted"] = reason
        st = self.st
        if st is not None and getattr(st, "open_", False):
            st.open_ = False
            try:
                st.m.speech_tokenizer.decoder.reset_streaming_state()
            except Exception:
                pass

    def stats(self):
        if self._u0 is not None:
            self.log["underrun_s"] = round(self.clock.underrun_s - self._u0, 3)
        return self.log

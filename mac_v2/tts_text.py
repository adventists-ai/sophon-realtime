"""Text and synthesis helpers for spoken replies on the tool path.

* clause_cut, completed_sentences: where a reply may be cut into speakable pieces.
* spell: the text as the talker gets it: digits as number words in German and English (de_numbers, en_numbers).
* TTS_FRAME_CAP, frame_cap, max_frames: the end bound of one synthesis.
* speak_text: full-text synthesis of one utterance on the shared TTS model.
* whole_utterance_repetition: the one place that widens the vendor repetition window to the whole utterance.
* TTS_LOCK: one synthesis at a time on the shared model (whole_utterance_repetition patches its sampler, and streamed synthesis in
  tool_speech steps the same model).
"""
import contextlib
import logging
import re
import threading

from de_numbers import spell_de
from en_numbers import spell_en

SAMPLE_RATE = 24000          # TTS output, Hz
FRAME_RATE = 12.5            # talker frames per second (one frame = 80 ms)

# Optional end bound per codec language (ToolConfig.tts_frame_cap): (frames per character, offset frames) of the text the talker
# gets, measured on clean clips so that none of them would have been cut. Units are characters of text.
TTS_FRAME_CAP = {"english": (1.3, 12), "german": (1.4, 12)}

# The CUDA release's talker sampling, with the repetition penalty over the whole utterance (not a last-64 window).
SAMPLING = dict(temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05)
STREAM_INTERVAL_S = 0.08

TTS_LOCK = threading.Lock()
log = logging.getLogger("sophon.tts")


@contextlib.contextmanager
def whole_utterance_repetition(model):
    """Hold TTS_LOCK and make the repetition penalty of model.generate() see every code-0 token of the utterance.

    Why a patch: the vendor _sample_token takes repetition_context_size (default 64), but the generation loop of generate() calls it
    without that argument and generate() has no parameter for it, so through generate() the penalty only ever sees the last 64 tokens.
    The release penalizes the whole history. Inside this block the shared model's _sample_token is wrapped so that
    repetition_context_size = len(generated_tokens) whenever a penalty applies; everything else passes through unchanged.
    charstream.StreamTTS needs no patch: it passes the window itself (rep_whole=True).

    The patch is on the shared model instance, so it must not overlap another synthesis: the block holds TTS_LOCK for its whole
    duration, including while the caller consumes the generator. TTS_LOCK is not re-entrant, so do not enter this block while holding
    it. On exit the instance attribute is restored to what it was before (or removed when there was none, so the class method is used
    again), also after an exception.
    """
    with TTS_LOCK:
        orig = getattr(model, "_sample_token", None)
        if orig is None:
            yield model
            return
        had_own = "_sample_token" in getattr(model, "__dict__", {})
        saved = model.__dict__["_sample_token"] if had_own else None

        def whole_history(logits, **kw):
            g = kw.get("generated_tokens")
            if g is not None and kw.get("repetition_penalty", 1.0) != 1.0:
                kw["repetition_context_size"] = max(1, len(g) if isinstance(g, (list, tuple)) else int(getattr(g, "size", 0)))
            return orig(logits, **kw)

        model._sample_token = whole_history
        try:
            yield model
        finally:
            if had_own:
                model._sample_token = saved
            else:
                try:
                    del model._sample_token
                except AttributeError:
                    model._sample_token = orig


def spell(text, lang):
    """The text as the talker gets it for codec language lang: digits as number words in German and English (streamed word by word,
    the talker misreads digit strings: '7:42 AM' as 'seven thousand forty-two', '07:42 Uhr' as '07:04 Uhr'); other languages
    unchanged."""
    if lang == "german":
        return spell_de(text)
    if lang == "english":
        return spell_en(text)
    return text


def frame_cap(lang, enabled=True):
    """(frames per character, offset) for lang, or None (unknown language, or the bound is disabled)."""
    return TTS_FRAME_CAP.get(lang) if enabled else None


def release_cap(n_chars):
    """Release end bound in frames for an utterance of n_chars characters."""
    return 12 * max(1, n_chars) + 60


def max_frames(n_chars, lang, use_frame_cap=False):
    """Frame bound of one full-text synthesis: the release bound, tightened by the per-language table when enabled."""
    cap = release_cap(n_chars)
    ab = frame_cap(lang, use_frame_cap)
    if ab is not None:
        cap = min(cap, int(ab[0] * n_chars + ab[1]))
    return cap


def completed_sentences(text):
    """The text up to its last sentence end, or "" (a budget-limited reply never ends in half a sentence)."""
    cuts = list(re.finditer(r"[.!?。！？](?=\s|$)", text))
    return text[:cuts[-1].end()].strip() if cuts else ""


def clause_cut(body, start, first=None):
    """End of the next speakable chunk in body[start:], or 0.

    The first chunk (first=True, default when start == 0) ends at a clause mark after at least 3 words; later chunks end at sentence
    ends. A chunk never ends after a digit followed by '.' (dates, ordinals) or after a common abbreviation, never between digits
    (12,50 / 1.5), and a run longer than 220 characters is cut at a comma."""
    if first is None:
        first = start == 0
    seg = body[start:]
    marks = r"[.!?;:]" if first else r"[.!?]"
    for m in re.finditer(marks + r"[\"'”)]*(?=\s+\S)" + (r"|,(?=\s+\S)" if first else ""), seg):
        pre = seg[:m.start()]
        if re.search(r"(?:\d|\b(?:Dr|Mr|Mrs|Ms|St|Nr|ca|bzw|usw|etc|z\.\s?B|vs|Prof|Hr|Fr))$", pre):
            continue
        if first and len(pre.split()) < 3:
            continue
        return start + m.end()
    if len(seg) > 220:
        k = seg.rfind(", ", 0, 220)
        if k > 40:
            return start + k + 1
    return 0


def speak_text(tts, voice, text, emit, cancelled, *, lang=None, default_lang="english", use_frame_cap=False):
    """Synthesize one whole utterance on the shared model and emit its audio as it is made. Returns (audio or None, stats or None).

    * lang: codec language tag; None picks it from the text (lang_tag.tts_lang_of; a tie keeps default_lang).
    * The talker gets spell(text, lang).
    * Release sampling (SAMPLING) with the repetition penalty over the whole utterance, and the end bound max_frames.
    * One synthesis at a time: whole_utterance_repetition holds TTS_LOCK while it patches the shared model's sampler.
    * The first charstream.FADE_MS of the audio fade in, as in charstream.StreamTTS (the first sentence of a turn), so every
      synthesis on the tool path starts the same way.
    """
    if not text or cancelled():
        return None, None
    if not lang:
        from lang_tag import tts_lang_of
        lang = tts_lang_of(text, default_lang)
    head = text[:60]
    text = spell(text, lang)
    log.debug("tts segment path=full lang=%s default=%s chars=%d digits_left=%d head=%r", lang, default_lang, len(text),
              sum(c.isdigit() for c in text), head)
    import numpy as np
    n = len(text)
    cap = max_frames(n, lang, use_frame_cap)
    if tts.sample_rate != SAMPLE_RATE:
        raise RuntimeError(f"the talker runs at {tts.sample_rate} Hz, not {SAMPLE_RATE}")
    from charstream import FADE_MS, fade_in
    parts, faded = [], False
    with whole_utterance_repetition(tts):
        gen = tts.generate(text=text, voice=voice, lang_code=lang, stream=True, streaming_interval=STREAM_INTERVAL_S,
                           max_tokens=cap, **SAMPLING)
        try:
            for chunk in gen:
                if cancelled():
                    break
                x = np.array(chunk.audio, dtype=np.float32)
                if not faded and len(x):
                    x, faded = fade_in(x, SAMPLE_RATE, FADE_MS), True
                parts.append(x)
                emit(x)
        finally:
            gen.close()
    frames = round(sum(len(x) for x in parts) / SAMPLE_RATE * FRAME_RATE)
    stats = {"lang": lang, "chars": n, "cap": cap, "frames": frames, "hit_cap": frames >= cap - 1}
    if not parts:
        return None, stats
    return np.concatenate(parts), stats

"""The turn's language at a call, and the optional short line said when a call is decided (ToolConfig.call_fill).

call_lang: the language of the user's words in a call's arguments, decided like a reply's codec tag (lang_tag.tts_lang_of). The
model's own notes in the arguments (a "context" line, often English in a German turn) don't vote; a tie keeps the conversation's
language. It sets the language of the fill line, of a timeout reply, and the default tag of the answer.

The fill line ("Let me check." / "Moment, ich schaue nach." / "我查一下。") plays when a call is decided, as the GPU gateway's fixed
lead-in does; the response that carries it ends with the call. Each language's line is synthesized once when the engine loads
(cache_fills) and replayed from that cache. The talker often ends a short line late and runs into its frame bound with silence, so a
clip is kept when its speech ended clearly before the bound (fill_verdict).
"""
import logging

import numpy as np

log = logging.getLogger("sophon.tts")

OUT_SR = 24000
FILL = {"english": "Let me check.", "german": "Moment, ich schaue nach.", "chinese": "我查一下。"}
FILL_MAX_S = 3.0               # a fill clip longer than this (trailing silence trimmed) is not cached
FILL_QUIET_S = 0.3             # a clip that hit its frame bound is usable when at least this much silence was trimmed
FILL_TRIES = 5

# Call arguments the model writes in its own words, not the user's: they don't decide the turn's language.
NOTE_KEYS = frozenset(("context", "responseStyle", "response_style", "notes", "reason"))


def _arg_text(args, keys):
    return " ".join(v for k, v in args.items() if isinstance(v, str) and keys(k))


def call_lang(call, conversation=None):
    """Codec tag of the turn's language at a call: the language of the user's words in the call ("question", else every argument
    except the model's own notes), decided like a reply's tag. A tie keeps the conversation's language; with none, the notes decide;
    None when nothing says."""
    from lang_tag import tts_lang_of
    args = call.get("arguments") if isinstance(call, dict) else None
    if not isinstance(args, dict):
        return conversation
    q = args.get("question")
    words = q if isinstance(q, str) and q.strip() else _arg_text(args, lambda k: k not in NOTE_KEYS)
    lang = tts_lang_of(words, None) if words.strip() else None
    if lang is None:
        lang = conversation
    if lang is None:
        notes = _arg_text(args, lambda k: True)
        lang = tts_lang_of(notes, None) if notes.strip() else None
    return lang


def fill_tag(lang, default="english"):
    """The FILL language for a turn language: lang if there is a line for it, else default, else English."""
    if lang in FILL:
        return lang
    return default if default in FILL else "english"


def trim_tail(pcm, sr=OUT_SR, win_s=0.04, keep_s=0.15):
    """pcm without its trailing near-silence (keeps keep_s after the last window above 3 % of the peak), and the seconds removed."""
    x = np.asarray(pcm, np.float32)
    w = int(sr * win_s)
    if len(x) < w:
        return x, 0.0
    env = np.sqrt(np.mean(x[: len(x) // w * w].reshape(-1, w) ** 2, axis=1))
    loud = np.nonzero(env > max(0.03 * float(env.max()), 1e-4))[0]
    if not len(loud):
        return x[:0], len(x) / sr
    end = min(len(x), (int(loud[-1]) + 1) * w + int(sr * keep_s))
    return x[:end], (len(x) - end) / sr


def fill_verdict(pcm, stats):
    """(usable PCM or None, reason). A clip that ran into its frame bound is usable when its speech ended at least FILL_QUIET_S before
    the bound. Too short or too long is not."""
    if pcm is None or stats is None:
        return None, "no audio"
    clip, cut = trim_tail(pcm)
    dur = len(clip) / OUT_SR
    if stats.get("hit_cap") and cut < FILL_QUIET_S:
        return None, f"ran into the frame bound while voiced ({dur:.2f} s)"
    if not 0.3 <= dur <= FILL_MAX_S:
        return None, f"{dur:.2f} s after trimming"
    return clip, f"{dur:.2f} s (trimmed {cut:.2f} s)"


def synth_fill(brain, lang, cancelled=lambda: False, emit=lambda a: None):
    """One frame-capped synthesis of the fill line for lang: (PCM if usable else None, reason)."""
    from tts_text import speak_text
    pcm, st = speak_text(brain.tts, brain.voice, FILL[lang], emit, cancelled, lang=lang, use_frame_cap=True)
    return fill_verdict(pcm, st)


def cache_fills(brain, tries=FILL_TRIES):
    """{codec tag: PCM} of the fill line in every language, up to `tries` syntheses each; a language without a usable clip is left
    out (its line is then synthesized when it is first needed)."""
    fills = {}
    for tag in FILL:
        why = []
        for _ in range(tries):
            pcm, reason = synth_fill(brain, tag)
            why.append(reason)
            if pcm is not None:
                fills[tag] = pcm
                break
        log.info("fill line %s: %s; tries: %s", tag, "cached" if tag in fills else "no usable clip", " | ".join(why))
    return fills

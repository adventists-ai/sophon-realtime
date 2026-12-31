"""The listener's sounds ("Mm-hm", "Okay", "Oh no"): what does not depend on the engine. No network, no event loop.

At a pause the model is asked once what a listener does now. It writes a letter (which kind of sound, or H = answer now, I = stay silent) and then the
sound itself, one to three words. The letter is also the turn decision (TurnPolicy.listened in turn.py); the engine synthesizes the words and plays them.
There is no list of phrases for any language: the model writes them. The two common kinds (A listening, B taking an instruction) are kept for the
session once written, so later pauses only wait for the letter.
"""
import re, time
import numpy as np

SOUND_KINDS = "ABCDEFG"; REUSED_KINDS = "AB"
GAP_S = {"A": 4.5}; GAP_OTHER_S = 2.0        # least time between two sounds
MIN_SPEECH_MS = 1100.0                       # no sound after less speech than this
REWRITE_EVERY = 4                            # every fourth use of a kept kind is written anew
MAX_AUDIO_S = 1.2
RATE = 24000


SCRIPTS = (("ja", "\u3040-\u30ff"), ("ko", "\uac00-\ud7af"), ("zh", "\u4e00-\u9fff"), ("ar", "\u0600-\u06ff"), ("ru", "\u0400-\u04ff"), ("he", "\u0590-\u05ff"), ("hi", "\u0900-\u097f"), ("th", "\u0e00-\u0e7f"), ("el", "\u0370-\u03ff"))


def script_of(t):
    """The writing of a text. Kana or hangul anywhere decides; otherwise the script with most letters, so a name in another script does not."""
    n = {k: len(re.findall("[%s]" % r, t)) for k, r in SCRIPTS}
    for k in ("ja", "ko"):
        if n[k]: return k
    n["latin"] = len(re.findall("[A-Za-z\u00c0-\u024f]", t)) / 3   # an alphabetic word against a character or two
    k = max(n, key=n.get); return k if n[k] else "latin"


def last_sentence(frames):
    """The 20 ms frames from the last pause of 0.35 s on (from an earlier one when that leaves under 1.5 s): a listener reacts to what was said last."""
    loud = [i for i, f in enumerate(frames) if float(np.sqrt(np.mean(f * f))) > 0.012]
    if not loud: return frames
    for a, b in zip(reversed(loud[:-1]), reversed(loud[1:])):
        if b - a >= 17 and loud[-1] - b >= 75: return frames[max(0, b - 10):]
    return frames


def note(last_said, recent):
    """What is added to the instructions once the assistant has spoken in this session."""
    said = (last_said or "").strip()
    if not said: return ""
    t = f"\nWhat you said last: {said[-120:]}\nUnless the user has changed the language, make the sound in the language of what you said last."
    return t + (f"\nSounds you have just made: {' '.join(recent[-3:])} Do not repeat them." if recent else "")


def parse(text):
    """'B Okay' -> ('B', 'Okay.'); the word is '' when there is none to say (H, I, or something too long to be a sound)."""
    text = " ".join(text.split()); kind, word = text[:1], text[1:].strip(" .:：")
    if kind not in SOUND_KINDS or not word or len(word.split()) > 4 or len(word) > 24: return kind, ""
    return kind, word if word[-1] in "!?。！？…" else word + ("。" if script_of(word) in ("zh", "ja") else ".")


def out_of_place(word, last_said, lang):
    """An English sound as the first one of a session set to Chinese: with nothing said yet the model falls back to it on a noise or a short word. Other languages are what it heard."""
    return lang == "zh" and not (last_said or "").strip() and script_of(word) == "latin"


def trim(x):
    """float32 at 24 kHz -> without silence at the ends, at most MAX_AUDIO_S long (faded out when cut)."""
    loud = np.where(np.abs(x) > 0.02)[0]
    if not loud.size: return x[:0]
    x = x[max(0, loud[0] - 240): loud[-1] + 960]; top = int(RATE * MAX_AUDIO_S)
    if x.size > top: x = x[:top].copy(); x[-3600:] *= np.linspace(1, 0, 3600, dtype=np.float32)
    return x


class Sounds:
    """The sounds of one session: which were made, and those of the common kinds the model has already written here."""
    def __init__(self, clock=time.monotonic):
        self.now = clock; self.recent = []; self.last_t = -1e9; self.kept = {}; self.uses = {}

    def due(self, kind, speech_ms):
        return speech_ms >= MIN_SPEECH_MS and self.now() - self.last_t >= GAP_S.get(kind, GAP_OTHER_S)

    def take(self, kind, last_said):
        """A kept (word, audio) of this kind, or None: then the model's own word is waited for."""
        n = self.uses[kind] = self.uses.get(kind, 0) + 1
        if kind not in REUSED_KINDS or n % REWRITE_EVERY == 0: return None
        script = script_of(last_said) if last_said else None; last = self.recent[-1] if self.recent and self.now() - self.last_t < 10 else None
        own = self.kept.get(kind, [])
        for i, (word, audio) in enumerate(own):
            if word != last and script in (None, script_of(word)): own.append(own.pop(i)); return word, audio
        return None

    def keep(self, kind, word, audio, last_said):
        """Only once the assistant has spoken: before that, nothing tells the language of the session for certain."""
        if kind in REUSED_KINDS and (last_said or "").strip() and all(word != w for w, _ in self.kept.get(kind, [])): self.kept.setdefault(kind, []).append((word, audio))

    def made(self, word): self.recent = (self.recent + [word])[-8:]; self.last_t = self.now()


class Load:
    """How many sessions have a user talking now. With more than `limit` (0 = no limit), a new utterance gets no sound and is answered as with the switch off."""
    def __init__(self, limit, window_s=20.0, clock=time.monotonic): self.limit = limit; self.window = window_s; self.now = clock; self.at = {}
    def talking(self, sid): self.at[sid] = self.now()
    def ok(self, sid):
        if self.limit <= 0: return True
        t = self.now(); return sum(t - a < self.window for k, a in self.at.items() if k != sid) < self.limit
    def gone(self, sid): self.at.pop(sid, None)

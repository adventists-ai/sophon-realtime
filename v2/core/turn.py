"""Sophon-Realtime v2 turn-taking core: a pure state machine, no network, no event loop.

The engine feeds 16 kHz mono float32 audio and the answers to the turn question; the policy returns actions for the engine to carry out,
in order. Every reply the policy decides on is a plain dict (the "reply record"); the engine attaches its own task to it
(r["task"]) and calls reply_done(r) when the reply ends. The policy keeps r["released"], r["gen"], r["frames"], r["t_rel"],
r["wait"], r["why_rel"], r["merged"]; the engine may set r["sent"] (seconds of reply audio sent, used only with MERGE_T <= 0).

Behaviour = v2gw-1.0.1 (online gw101, sophon-ops v2/gateway) with every default unchanged.

Actions (tuples, first element is the kind):
  ("speech_started",)                    send input_audio_buffer.speech_started
  ("start", r)                           prepare a reply for the current utterance (not released yet): create its task
  ("stop", r, why)                       cancel reply r (why: resumed | stale | barge_in | new_response | ...)
  ("ask", thr, gen, frames)              ask the turn question on these frames; call answer(p, pb, thr, gen) with the result
  ("release", r, why)                    reply r is released (the turn is judged finished): let it speak
  ("drop_short", why, speech_ms)         a short sound over a playing reply was ignored (log only)
  ("long_voice", gen, speech_ms)         the user has been speaking for max(BARGE_MS, 200) ms in this utterance (every voiced frame from then on)
  ("ask_side", gen, frames, said)        SIDE_GATE: a voice over a playing reply reached BARGE_MS; ask the turn question now (said = what the reply
                                         has said so far) and call answer_side(p, ps, gen); the barge-in waits for that answer
  ("draft", gen, frames)                 BACKCHANNEL: ask the model what a listener does now; call listened(letter, gen) as soon as its first letter is there
  ("resume", r, cut)                     SIDE_RESUME: the utterance was side talk / a backchannel over the reply cut by it: r is a new, released
                                         reply that goes on from where cut stopped (r["resume_said"] = what cut had said; cut["r"] = the cut reply)

Side gate (SIDE_GATE=1, off by default; needs the 6-option turn question, TURN_QV=3, whose answers give ps = P(side talk / background)):
  - a voice over a playing reply is put to the turn question at BARGE_MS before it stops the reply; side talk -> the reply keeps playing;
  - at a check, an utterance that came over a reply is side talk when ps >= SIDE_THR (and ps > p), or a backchannel when pb >= SIDE_THR
    (BC_DROP=1, pb > p and pb > ps); with no reply around it needs ps >= SIDE_THR_IDLE and an earlier answered turn;
  - such an utterance is dropped, never answered; a reply it cut goes on from where it stopped (SIDE_RESUME=1, within 15 s).
  SIDE_IDLE=0: only utterances over a reply are judged; with no reply around nothing is dropped (replay 12-15: same gains, far fewer misses).
  No loudness rule: a quiet voice is not taken for background (BK 12-15: the user may be farther from the microphone).

Listener's sounds (BACKCHANNEL=1, off by default; see backchannel.py): P(finished) at a pause between two sentences is as high as at the end of a turn,
so the first pause of "Looking good. Close the hatch." used to be answered over the second sentence. With the switch on
  - after bc_min_s of speech the model is asked at bc_draft s of silence what a listener does now; its letter is the turn decision, and no turn question is asked:
    H (a question to the assistant) releases the reply at once; I (not finished) waits, and is asked again at bc_again; A-G are answered after
    bc_hold[letter] s of silence, while the engine plays the short sound the model wrote. The user who goes on is not talked over by a reply;
  - a shorter utterance is still judged by the turn question, and released once bc_confirm s of silence have passed;
  - if the model cannot be asked, the utterance goes back to the turn question. The fallback is unchanged.
  With SIDE_GATE=1 an utterance that came over a reply is still judged by the turn question; with no reply around, SIDE_IDLE only judges short utterances.
  The engine clears bc_ok for a new utterance when the machine is busy: that utterance is handled as with the switch off.
"""
import math, os, time
import numpy as np

SR = 16000
FRAME = 320   # 20 ms


def _f(env, k, d): return float(env.get(k, d))


class TurnConfig:
    """All turn-taking parameters. from_env() reads the same environment variables as v2gw-1.0.1, with the same defaults."""
    def __init__(self, **kw):
        self.vad_min, self.vad_k, self.onset_fr = 0.012, 3.5, 5
        self.barge_ms = 450.0
        self.spec_at, self.spec_short, self.spec_min, self.long_s = 0.2, 0.05, 0.3, 6.0
        self.checks = [0.2, 0.35, 0.5, 0.8, 1.3, 2.0]
        self.thrs = [0.8, 0.7, 0.55, 0.4, 0.3, 0.2]
        self.fallback = 1.4
        self.merge_t, self.merge_s = 2.0, 8.0
        self.side_gate, self.side_thr, self.side_thr_idle, self.side_resume, self.bc_drop, self.side_idle = False, 0.5, 0.9, True, True, True
        self.backchannel, self.bc_draft, self.bc_min_s, self.bc_confirm = False, 0.12, 1.0, 0.75
        self.bc_again = [0.5, 0.9, 1.4]; self.bc_hold = dict(A=1.0, B=0.75, C=1.1, D=1.0, E=1.0, F=1.0, G=1.0)
        for k, v in kw.items():
            if not hasattr(self, k): raise TypeError(k)
            setattr(self, k, v)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        return cls(vad_min=_f(env, "VAD_MIN", "0.012"), vad_k=_f(env, "VAD_K", "3.5"), onset_fr=int(env.get("ONSET_FR", "5")),
                   barge_ms=_f(env, "BARGE_MS", "450"), spec_at=_f(env, "SPEC_AT", 0.2), spec_short=_f(env, "SPEC_SHORT", 0.05),
                   long_s=_f(env, "LONG_S", "6"),
                   checks=[float(x) for x in env.get("TURN_CHECKS", "0.2,0.35,0.5,0.8,1.3,2.0").split(",")],
                   thrs=[float(x) for x in env.get("TURN_THRS", "0.8,0.7,0.55,0.4,0.3,0.2").split(",")],
                   fallback=_f(env, "FALLBACK", 1.4), merge_t=_f(env, "MERGE_T", "2.0"), merge_s=_f(env, "MERGE_S", 8.0),
                   side_gate=env.get("SIDE_GATE", "0") == "1", side_thr=_f(env, "SIDE_THR", "0.5"), side_thr_idle=_f(env, "SIDE_THR_IDLE", "0.9"),
                   side_resume=env.get("SIDE_RESUME", "1") == "1", bc_drop=env.get("BC_DROP", "1") == "1", side_idle=env.get("SIDE_IDLE", "1") == "1",
                   backchannel=env.get("BACKCHANNEL", "0") == "1")


class TurnPolicy:
    def __init__(self, cfg=None, clock=time.monotonic):
        self.c = cfg or TurnConfig.from_env(); self.now = clock
        self.noise = 0.003; self.voiced = 0; self.in_utt = False; self.utt = []; self.pre = []
        self.speech_ms = 0.0; self.sil_ms = 0.0; self.next_check = 0; self.gen = 0
        self.asking = False; self.reply = None; self.pend = None; self.rem = np.zeros(0, np.float32); self.t_sil = 0.0; self.max_pf = 0.0
        self.side_utt = False; self.side_asked = False; self.side_wait = False; self.cut = None; self.side_why = None
        self.bc_ok = True; self.bc = False; self.heard = []; self.draft_gen = -1; self.drafting = False; self.letter = ""; self.ndraft = 0; self.confirmed = (-1, 0.0)   # listener's sounds; heard: those played in this utterance

    # ---- engine -> policy -------------------------------------------------------------------------------------------------
    def feed(self, x):
        """x: float32 samples. Returns the actions for this audio, in order."""
        c = self.c; out = []
        x = np.concatenate([self.rem, x]); n = len(x) // FRAME; self.rem = x[n * FRAME:]
        for k in range(n):
            f = x[k * FRAME:(k + 1) * FRAME]; r = float(np.sqrt(np.mean(f * f) + 1e-12)); v = r > max(c.vad_min, c.vad_k * self.noise)
            if not self.in_utt:
                self.pre.append(f); self.pre = self.pre[-30:]
                if v:
                    self.voiced += 1
                    if self.voiced >= c.onset_fr:
                        self.in_utt = True; self.utt = list(self.pre); self.pre = []; self.speech_ms = 60.0; self.sil_ms = 0.0; self.next_check = 0; self.gen += 1; self.max_pf = 0.0
                        self.pend = None; self.side_utt = False; self.side_asked = False; self.side_wait = False; self.cut = None; self.side_why = None
                        self.bc = c.backchannel and self.bc_ok; self.heard = []
                        if self.reply is not None and self.reply.get("released") and c.barge_ms > 0:
                            self.pend = self.reply   # barge only once the voice lasts BARGE_MS; speech_started is held back too
                        else:
                            out.append(("speech_started",))
                            if self.reply is not None and self.reply.get("released"): self._barge(out)
                else: self.voiced = 0; self.noise = 0.98 * self.noise + 0.02 * min(r, 0.05)
                continue
            self.utt.append(f)
            if v:
                if self.sil_ms > 0:
                    self.gen += 1
                    if self.reply is not None and not self.reply.get("released"): self._stop(out, "resumed")
                self.speech_ms += 20; self.sil_ms = 0.0; self.next_check = 0
                if self.speech_ms >= max(c.barge_ms, 200.0): out.append(("long_voice", self.gen, self.speech_ms))   # the engine stops a verbatim say the user talks over
                if self.pend is not None and self.speech_ms >= c.barge_ms and c.side_gate and not self.side_asked:
                    self.side_asked = True; self.side_wait = True   # side gate: ask first; the barge-in waits for the answer (answer_side)
                    out.append(("ask_side", self.gen, list(self.utt), self.pend.get("said") or ""))
                if self.pend is not None and self.speech_ms >= c.barge_ms and not self.side_wait:
                    out.append(("speech_started",))
                    if self.reply is self.pend: self._barge(out)
                    self.pend = None
            else:
                if self.sil_ms == 0: self.t_sil = self.now()
                self.sil_ms += 20
            if self.speech_ms < 120:
                if self.sil_ms > 600: self.in_utt = False; self.voiced = 0; self.pend = None
                continue
            sil = self.sil_ms / 1000
            if self.reply is None and sil >= (c.spec_at if self.speech_ms >= c.long_s * 1000 else c.spec_short) and self.speech_ms >= c.spec_min * 1000: self._start(out)
            over = c.side_gate and (self.cut is not None or (self.reply is not None and self.reply.get("released")))   # the side gate needs the turn question's answers
            listening = self.bc and not over and self.speech_ms >= c.bc_min_s * 1000
            if listening and self.pend is None: self._draft(out, sil)
            if not listening and not self.asking and self.next_check < len(c.checks) and sil >= c.checks[self.next_check]:
                thr = c.thrs[self.next_check]; self.next_check += 1; self.asking = True; out.append(("ask", thr, self.gen, list(self.utt)))
            if self.bc and self.confirmed[0] == self.gen and sil >= self.confirmed[1]: self._release(out, "heard")
            if sil >= c.fallback: self._release(out, "fallback")
        return out

    def answer(self, p, pb, thr, gen, ps=0.0, answered_before=True):
        """The turn question came back (p = P(finished), pb = P(backchannel), ps = P(side talk / background), 0 with the 4-option
        question); p=None if it failed. answered_before: the session has an answered turn (the side gate never drops a first turn). Returns actions."""
        self.asking = False; out = []; c = self.c
        if p is None: return out
        self.max_pf = max(self.max_pf, p)
        if c.side_gate and gen == self.gen and self.in_utt:
            over = self.cut is not None or (self.reply is not None and self.reply.get("released"))   # this utterance came over a reply
            if ps > p and (ps >= c.side_thr if over else (c.side_idle and ps >= c.side_thr_idle and answered_before)): self.side_utt = True; self.side_why = "side"
            if c.bc_drop and over and pb >= c.side_thr and pb > p and pb > ps: self.side_utt = True; self.side_why = "backchannel"
            if self.side_utt and c.side_resume: self._side_resume(out); return out
        if gen == self.gen and self.in_utt and p >= thr:
            if self.bc and self.sil_ms < c.bc_confirm * 1000: self.confirmed = (gen, c.bc_confirm)
            else: self._release(out, "model")
        return out

    def listened(self, letter, gen):
        """The model's letter for this pause (see ("draft", ...)); None if it could not be asked. Returns actions."""
        out = []
        if gen != self.draft_gen: return out
        self.drafting = False
        if gen != self.gen or not self.in_utt: return out
        if letter == "H": self._release(out, "question")
        elif letter in self.c.bc_hold: self.letter = letter; self.confirmed = (gen, self.c.bc_hold[letter])
        elif letter == "I": self.letter = "I"
        else: self.bc = False
        return out

    def answer_side(self, p, ps, gen):
        """The early side-gate question (ask_side) came back; p=None if it failed (then the barge-in goes ahead). Returns actions."""
        out = []
        if gen != self.gen or not self.side_wait: return out
        self.side_wait = False
        if p is not None and ps >= self.c.side_thr and ps > p: self.side_utt = True; self.side_why = "side_early"; self.pend = None
        if self.pend is not None and self.speech_ms >= self.c.barge_ms:
            out.append(("speech_started",))
            if self.reply is self.pend: self._barge(out)
            self.pend = None
        return out

    def release_now(self, why):
        """The client ends the turn (input_audio_buffer.commit, response.create while the user is speaking)."""
        out = []; self._release(out, why); return out

    def start_external(self, r):
        """A reply that bypasses turn-taking (response.create, chat completions): r is already released."""
        out = []; self._stop(out, "new_response"); self.reply = r; return out

    def cancel(self, why):
        out = []; self._stop(out, why); return out

    def reply_done(self, r):
        if self.reply is r: self.reply = None

    def frames(self): return list(self.utt)

    # ---- internals --------------------------------------------------------------------------------------------------------
    def _stop(self, out, why):
        r = self.reply; self.reply = None
        if r is not None: out.append(("stop", r, why))

    def _start(self, out):
        r = dict(released=False, gen=self.gen, frames0=list(self.utt), t0=self.now()); self.reply = r; out.append(("start", r))

    def _barge(self, out):
        c = self.c; r0 = self.reply   # the user went on talking right after we took the turn: what they said before belongs to THIS utterance
        if r0 is None: return
        if (((self.now() - r0.get("t_rel", 0)) < c.merge_t) if c.merge_t > 0 else (r0.get("sent", 0.0) < c.merge_s)) and r0.get("frames"):
            self.utt = (r0["frames"] + self.utt)[-6000:]; r0["merged"] = True; self.speech_ms += 20.0 * len(r0["frames"])
        if c.side_gate and c.side_resume and r0.get("released") and not r0.get("merged"): self.cut = dict(r=r0, t=self.now())
        self._stop(out, "barge_in")

    def _draft(self, out, sil):
        c = self.c
        if self.draft_gen != self.gen:
            if sil < c.bc_draft: return
            self.ndraft = 0
        elif self.letter == "I" and not self.drafting and self.ndraft < len(c.bc_again) and sil >= c.bc_again[self.ndraft]: self.ndraft += 1
        else: return
        self.draft_gen = self.gen; self.drafting = True; self.letter = ""; out.append(("draft", self.gen, list(self.utt)))

    def _release(self, out, why):
        c = self.c
        if not self.in_utt: return
        if c.side_gate and self.side_utt:
            if c.side_resume: self._side_resume(out)
            else: self._drop(out, "side_gate")
            return
        if self.pend is not None:
            if self.reply is self.pend and self.speech_ms < c.barge_ms:
                self._drop(out, why); return
            self.pend = None; out.append(("speech_started",))   # the reply ended meanwhile: an ordinary new turn
        if self.reply is None or self.reply["gen"] != self.gen:
            if self.reply is not None: self._stop(out, "stale")
            self._start(out)
        r = self.reply; r["frames"] = list(self.utt); r["released"] = True; r["why_rel"] = why; r["t_rel"] = self.now(); r["wait"] = round(r["t_rel"] - self.t_sil, 3)
        out.append(("release", r, why))
        self.in_utt = False; self.voiced = 0; self.utt = []; self.speech_ms = 0.0; self.sil_ms = 0.0; self.next_check = 0

    def _drop(self, out, why):
        out.append(("drop_short", why, self.speech_ms))
        self.pend = None; self.in_utt = False; self.voiced = 0; self.utt = []; self.speech_ms = 0.0; self.sil_ms = 0.0; self.next_check = 0

    def _side_resume(self, out):
        cut, self.cut = self.cut, None
        if self.reply is not None and not self.reply.get("released"): self._stop(out, "side")
        self._drop(out, "side_gate")
        said = ((cut or {}).get("r") or {}).get("said", "")
        if not (cut and self.now() - cut["t"] < 15 and said.strip() and self.reply is None): return
        now = self.now(); r = dict(released=True, gen=self.gen, resume_said=said, frames=[], why_rel="side_resume", t0=now, t_rel=now, wait=0.0)
        self.reply = r; out.append(("resume", r, cut))

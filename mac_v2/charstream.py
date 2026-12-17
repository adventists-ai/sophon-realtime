"""Character-level streaming for Sophon-TTS-Flash on MLX (Claude 2026-12-08).

The reply is one continuous synthesis: text is pushed into the talker while the speaker is still writing it, so prosody does not
restart at every clause (the clause-by-clause synthesis of the first MLX release restarted it, which is audible as a break).

This is Qwen3-TTS "streaming text" mode: the prefill carries the role, the codec prefix and the FIRST text token; every later talker
step adds one more text token to the codec embedding of the previous step, then tts_eos when the text is complete, then tts_pad.

Rules taken from the Linux gateway (where breaking them cost 30-40 points of spoken accuracy):
  * never let the talker run on padding while the text is still open: it drifts into silence and ends the utterance early.
    Here the talker simply PAUSES (no step is taken) when it has consumed all the text and enough audio is already queued;
  * the talker may not emit its end token while the segment is open (the end token is masked out);
  * keep each synthesis short: the caller closes the segment at a clause end after SEG_MAX characters, and before any long wait.

Edges of each synthesis (the same as the GPU engine and plugin, #36 / #57):
  * the first FADE_MS of audio fades in (raised cosine), so a talker that starts on a transient does not click;
  * once the segment is closed, it ends after END_QUIET_S of quiet audio (below QUIET_DBFS) after the end of the text, and in any
    case after CAP_PER_TOK steps per text token plus CAP_EXTRA (12.5 steps = 1 s), so a talker that does not emit its end token
    cannot run on in silence for many seconds.
"""
import time
import mlx.core as mx
import numpy as np

FADE_MS = 20.0          # fade-in at the start of every synthesis, ms (0 = off)
END_QUIET_S = 1.0       # closed segment: stop after this much quiet audio once the whole text has been read (0 = off)
QUIET_DBFS = -50.0      # a decoded chunk is quiet when its RMS is below this
CAP_PER_TOK = 12        # closed segment: at most this many talker steps per text token ...
CAP_EXTRA = 60          # ... plus this many (the GPU plugin's runaway cap)


def fade_in(w, sr, ms=FADE_MS):
    """raised-cosine fade over the first `ms` of a float waveform (returns a new array)"""
    n = min(len(w), int(sr * ms / 1000))
    if n <= 0: return w
    w = np.array(w, dtype=np.float32, copy=True); w[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32)); return w


def is_quiet(w, dbfs=QUIET_DBFS):
    return len(w) == 0 or float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) < 10 ** (dbfs / 20)


class StreamTTS:
    def __init__(self, model, voice="chelsie", lang="english", temperature=0.7, chunk_s=0.08, top_k=50, top_p=1.0, rep=1.05, steps_per_tok=0.0,
                 fade_ms=FADE_MS, end_quiet_s=END_QUIET_S, cap_per_tok=CAP_PER_TOK, cap_extra=CAP_EXTRA):
        self.k = steps_per_tok
        self.fade_ms = fade_ms; self.end_quiet_s = end_quiet_s; self.cap_per_tok = cap_per_tok; self.cap_extra = cap_extra
        self.m = model; self.voice = voice; self.lang = lang; self.temp = temperature; self.top_k = top_k; self.top_p = top_p; self.rep = rep
        self.chunk = max(1, int(round(chunk_s * 12.5))); self.sr = model.sample_rate; self.open_ = False
        tc = model.config.talker_config; self.tc = tc; self.eos_id = tc.codec_eos_token_id
        self.sup_open = [i for i in range(tc.vocab_size - 1024, tc.vocab_size)]                 # while open: the end token is masked too
        self.sup_closed = [i for i in self.sup_open if i != self.eos_id]
        T = model.talker; tt = mx.array([[model.config.tts_bos_token_id, model.config.tts_eos_token_id, model.config.tts_pad_token_id]])
        e = T.text_projection(T.get_text_embeddings()(tt)); self.bos_e, self.eos_e, self.pad_e = e[:, 0:1], e[:, 1:2], e[:, 2:3]
        mx.eval(self.bos_e, self.eos_e, self.pad_e)

    # ------------------------------------------------------------------ text side
    def _tok(self, text):
        return self.m.tokenizer.encode(text)

    def _temb(self, ids):
        T = self.m.talker; return T.text_projection(T.get_text_embeddings()(mx.array([ids])))

    def open(self):
        """start a new utterance (segment)"""
        self.text = ""; self.fed = 0; self.ids = []; self.trail = []; self.closed = False; self.eos_fed = False; self.done = False
        self.cache = None; self.codes = []; self.tok_hist = []; self.dec = 0; self.next_in = None; self.next_codec = None; self.started = False; self.waiting = False; self.steps = 0; self.open_ = True
        self.faded = False; self.quiet = 0.0; self.ended = False
        self.m.speech_tokenizer.decoder.reset_streaming_state()

    def push(self, text):
        """add text the speaker has written. Tokens are released when stable (the last token of open text may still change)."""
        self.text += text; self._release()

    def close(self):
        self.closed = True; self._release()

    def _release(self):
        ids = self._tok(self.text)
        stable = ids if self.closed else ids[:-1]
        if stable[: len(self.ids)] != self.ids[: len(stable)] and len(stable) >= len(self.ids):
            stable = self.ids + stable[len(self.ids):]          # BPE re-segmented an already-fed token: keep what was fed
        new = stable[len(self.ids):]
        if new:
            self.ids += new; em = self._temb(new); self.trail += [em[:, i:i + 1] for i in range(len(new))]

    # ------------------------------------------------------------------ talker side
    def _prefill(self):
        m = self.m; T = m.talker; tc = self.tc
        role = self._temb(self._tok("<|im_start|>assistant\n"))
        lang_id = (tc.codec_language_id or {}).get(self.lang.lower()) if self.lang and self.lang.lower() != "auto" else None
        pre = [tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id] if lang_id is None else [tc.codec_think_id, tc.codec_think_bos_id, lang_id, tc.codec_think_eos_id]
        ce = T.get_input_embeddings()(mx.array([pre]))
        spk = None
        if self.voice and self.voice.lower() in (tc.spk_id or {}): spk = T.get_input_embeddings()(mx.array([[tc.spk_id[self.voice.lower()]]]))
        suf = T.get_input_embeddings()(mx.array([[tc.codec_pad_id, tc.codec_bos_id]]))
        ce = mx.concatenate([ce, spk.astype(ce.dtype).reshape(1, 1, -1), suf] if spk is not None else [ce, suf], axis=1)
        n = ce.shape[1] - 2
        comb = mx.concatenate([mx.broadcast_to(self.pad_e, (1, n, self.pad_e.shape[-1])), self.bos_e], axis=1) + ce[:, :-1]
        first = self.trail.pop(0)
        x = mx.concatenate([role, comb, first + ce[:, -1:]], axis=1)
        self.cache = T.make_cache(); self.code_cache = T.code_predictor.make_cache(); self.next_in = x

    def _text_in(self):
        if self.trail: return self.trail.pop(0), "text"
        if self.closed and not self.eos_fed: self.eos_fed = True; return self.eos_e, "eos"
        return self.pad_e, "pad"

    def _step(self):
        m = self.m; T = m.talker; tc = self.tc
        if self.next_in is not None: x, kind = self.next_in, "prefill"; self.next_in = None
        else: te, kind = self._text_in(); x = te + self.next_codec
        logits, hidden = T(x, cache=self.cache)
        # while the text is open the end token is allowed only on a padding step: there it means "everything given so far has been
        # spoken". That step is then undone (the KV cache is trimmed) and the talker waits for more text instead of ending the utterance
        # or inventing words (masking the end token on padding makes it babble).
        sup = self.sup_closed if (self.closed or kind == "pad") else self.sup_open
        tok = m._sample_token(logits, temperature=self.temp, top_k=self.top_k, top_p=self.top_p, repetition_penalty=self.rep,
                              generated_tokens=self.tok_hist or None, suppress_tokens=sup)
        is_eos = tok[0, 0] == self.eos_id
        if not self.closed and kind == "pad":
            mx.eval(is_eos)
            if bool(is_eos.item()):
                for c in self.cache: c.trim(1)
                self.waiting = True; return
        codes = [tok]; ch = hidden[:, -1:, :]
        for c in self.code_cache: c.keys = None; c.values = None; c.offset = 0
        for i in range(tc.num_code_groups - 1):
            ci = mx.concatenate([ch, T.get_input_embeddings()(tok)], axis=1) if i == 0 else T.code_predictor.codec_embedding[i - 1](codes[-1])
            cl, self.code_cache, _ = T.code_predictor(ci, cache=self.code_cache, generation_step=i)
            codes.append(m._sample_token(cl, temperature=self.temp, top_k=self.top_k, top_p=self.top_p))
        emb = T.get_input_embeddings()(tok)
        for i, c in enumerate(codes[1:]): emb = emb + T.code_predictor.codec_embedding[i](c)
        self.next_codec = emb; mx.eval(self.next_codec, is_eos); self.steps += 1
        if bool(is_eos.item()): self.done = True; return
        self.tok_hist.append(int(tok[0, 0])); self.codes.append(mx.concatenate(codes, axis=1))

    def _decode(self, final=False):
        n = len(self.codes) - self.dec
        if n <= 0 or (n < self.chunk and not final): return None
        c = mx.transpose(mx.stack(self.codes[self.dec:], axis=1), (0, 2, 1)); mx.eval(c)
        w = self.m.speech_tokenizer.decoder.streaming_step(c).squeeze(1)[0]; mx.eval(w); self.dec = len(self.codes)
        return np.array(w, dtype=np.float32)

    def _emit(self, a):
        """fade in the first audio of the synthesis; once the text is fully read, count trailing quiet audio"""
        if a is None or len(a) == 0: return None
        if not self.faded:
            self.faded = True
            if self.fade_ms > 0: a = fade_in(a, self.sr, self.fade_ms)
        if self.eos_fed and self.end_quiet_s > 0:
            self.quiet = self.quiet + len(a) / self.sr if is_quiet(a) else 0.0
            if self.quiet >= self.end_quiet_s: self.ended = True
        return a

    def _over(self):
        """closed segment that should end now: quiet after the text, or past the runaway cap"""
        return self.closed and (self.ended or (self.cap_per_tok > 0 and self.steps >= self.cap_per_tok * max(1, len(self.ids)) + self.cap_extra))

    def run(self, ahead=lambda: 0.0, target=1.2, max_steps=4000):
        """generate audio. While the text is open: step while there is unconsumed text, or while less than `target` seconds of audio
        are queued ahead of playback (ahead() is supplied by the caller); otherwise pause. After close(): run to the end token."""
        if not self.open_: return
        if not self.started:
            if not self.trail: return
            self._prefill(); self.started = True
        for _ in range(max_steps):
            if self.done: break
            if self._over(): self.done = True; break
            if self.trail or self.closed: self.waiting = False
            if self.waiting: break                                   # all text so far is spoken: wait for more
            if not self.closed and not self.trail:
                # text consumed: the talker may run on padding only to speak what it was already given (about STEPS_PER_TOK steps per
                # text token); beyond that it starts inventing words, so it pauses and waits for the next clause
                if ahead() >= target or self.steps >= self.k * len(self.ids): break
            self._step()
            a = self._emit(self._decode())
            if a is not None: yield a
        if self.done:
            a = self._emit(self._decode(final=True))
            if a is not None: yield a
            self.open_ = False

    def finish(self, ahead=lambda: 0.0):
        """close the segment and speak everything that is left"""
        if not self.open_: return
        self.close()
        if not self.started and not self.trail: self.open_ = False; return
        yield from self.run(ahead, target=1e9, max_steps=3000)
        if not self.done:          # safety: never hang on a segment
            a = self._emit(self._decode(final=True))
            if a is not None: yield a
            self.open_ = False

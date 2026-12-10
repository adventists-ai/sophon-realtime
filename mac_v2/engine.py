"""Sophon-Realtime v2 (27B) on Apple silicon (MLX): the full-duplex engine.

Brain  = the reply loop of the Linux gateway (gateway.py) on ONE GPU: turn question, thinker and speaker are the same DuplexJev-27B weight; the speaker writes
         clause by clause, each clause seeing the thought that has really arrived; the conclusion waits for the thought; Sophon-TTS-Flash speaks every clause.
Session = the full-duplex loop of the first Mac engine, unchanged in behaviour: 20 ms energy VAD, the model's own turn question at the silence check points,
         merge when the user goes on talking, barge-in (the history keeps what was actually heard), "mm-hmm" continues a cut reply, multi-turn history.
live.py talks to it with a microphone and speakers (echo cancellation in aec.py)."""
import collections, hashlib, json, os, random, re, threading, time, uuid, queue
import numpy as np, mlx.core as mx, mlx.nn as nn
from mlx_lm import load as lm_load
from mlx_lm.models.cache import make_prompt_cache
from mlx_audio.tts.utils import load_model as tts_load
from mlx_ear import load_ear, embed_audio
from charstream import StreamTTS
from lang_tag import tts_lang_of
E_ = os.environ.get; HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000; LET = "ABCDEFGHIJ"
MINI_AB = {"zh": "用户说完了吗？A. 说完了 B. 没说完 只答字母。", "en": "Has the user finished? A. finished B. not finished Letter only."}
STREAM_S = float(E_("SOPHON_STREAM_S", "0.08"))   # talker chunk length
FIRST_MS = int(E_("SOPHON_FIRST_MS", "20"))       # first turn question after this much silence
CHECKS = [0.2, 0.35, 0.5, 0.8, 1.3, 2.0]; THRS = [float(x) for x in E_("SOPHON_TURN_THRS", "0.7,0.6,0.5,0.35,0.25,0.15").split(",")]; FALLBACK_S = 2.0; MERGE_WINDOW = 2.0
SHARED = True
HIST_TURNS = 4; HIST_SEC = 120.0
BUD, LEAD, HOLD_MAX, END_MAX, TCHUNK = int(E_("SOPHON_BUDGET", 1600)), float(E_("SOPHON_LEAD", 0.4)), float(E_("SOPHON_HOLD_MAX", 3.0)), float(E_("SOPHON_END_MAX", 8.0)), 6
CUT = re.compile(r"[，。！？；,.!?;\n]"); CONC = re.compile(r"answer is|答案是", re.I)
# guards of the Linux gateway (v2gw_g2): before the thought is done, a clause that opens with a bare verdict word, or states a number, is held like a conclusion
VG, VGN = E_("SOPHON_VG", "1") == "1", E_("SOPHON_VGN", "1") == "1"
NUMW = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b|[一二三四五六七八九十两]个", re.I)
VERD = re.compile(r"^\W*(yes|no|valid|invalid|true|false|是的|不是|对|不对)\b\W", re.I)
if E_("SOPHON_VG2", "1") == "1": VERD = re.compile(VERD.pattern + r"|\b(is|are|was|were)\s+(not\s+)?(deductively\s+|logically\s+)?(valid|invalid)\b|\b(does|do)\s*(n.t|not)\s+(logically\s+)?follow\b|\bnot\s+valid\b|不成立|是成立", re.I)
CHARSTREAM = E_("SOPHON_CHARSTREAM", "1") == "1"   # one continuous synthesis per reply (text streamed into the talker); 0 = clause by clause
SEG_MAX = int(E_("SOPHON_SEG_MAX", "150"))         # close the synthesis at the first clause end after this many characters
TTS_AHEAD = float(E_("SOPHON_TTS_AHEAD", "1.2"))   # the talker pauses when this much audio is queued and it has no new text
TAGS = E_("SOPHON_TAGS", "0") == "1"
def concl(t): return bool(CONC.search(t) or (VG and VERD.search(t)) or (VGN and NUMW.search(t)))
FILL = {"en": [" Let me", " Hold on, let me"], "zh": [" 让我", " 等一下，我"]}
CL = "\n\nI have used up my reasoning budget, so I commit to the most likely answer now. The answer is:"
SPK_CHECK_MS = 900          # speech this long is compared with the owner's voice (a shorter stretch gives too noisy an embedding)
OWNER_N = 5                 # the owner's voice is the mean of up to this many of their utterances
BYSTANDER_QUIET_MS = 600    # after speech that is not the owner's, input is ignored until the room has been this quiet
NOISE_CAP = 0.02   # the ambient-floor estimate never rises above this RMS, so speech is still detectable in a loud room
ECHO_K_START, ECHO_K, ECHO_ADAPT_S = 0.5, 0.12, 3.0   # speech threshold while playing = k x playback loudness (see Session.feed)
BC_RESUME, BC_THR, BC_WINDOW = True, 0.5, 4.0   # user only says "mm-hmm" over a reply that got cut: continue that reply (as the server)
RECHECK_MS = 900   # a turn question takes ~0.85 s on an M4 Max: don't start one that would still be running at the fallback
TURN_Q = {"zh": ("用户现在处于什么话轮状态？", ["话说完了，可以接话", "句子没说完，还在继续", "简短附和，不是要接话", "还在组织语言，或要求先等一下"]),
          "en": ("Has the user finished speaking?", ["finished, the assistant can reply", "not finished, still talking",
                                                      "just a backchannel, not taking the turn", "hesitating or asking to wait"])}
TPL = {"en": ("Question: {q}", "Options:", "Answer with only the letter of the correct option.", "The user said: <|audio|>", 'The assistant had just said: "{c}"'),
       "zh": ("问题：{q}", "选项：", "请只回答正确选项的字母。", "用户说：<|audio|>", "助手刚才说的是：“{c}”")}
def perm_of(qid, opts, seed=0):
    key = "\x1f".join([qid, "\x1e".join(opts), str(seed)]).encode()
    rng = random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))
    p = list(range(len(opts))); rng.shuffle(p); return p


def resample(a, si, so):
    n = int(round(len(a) * so / si))
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32) if n > 1 else a


def _cp(x): return None if x is None else (type(x)(_cp(y) for y in x) if isinstance(x, (list, tuple)) else mx.array(x))

_SETTLE_WARNED = set()
def _settle_warn(where, exc):
    if where not in _SETTLE_WARNED: _SETTLE_WARNED.add(where); print(f"settle: {where}: {exc!r}", flush=True)
def settle(obj, _depth=0):
    """Evaluate every MLX array the shared Brain keeps between jobs. MLX binds an unevaluated array to the stream of the thread that
    built it; each realtime session runs its own worker thread, so a lazy array left on the Brain by one session's thread fails in
    the next one with 'There is no Stream(gpu, N) in current thread' (reproduced with mlx 0.32.5). Cheap when already evaluated.
    Caches are read through their fields (KVCache keys/values, ArraysCache/MambaCache .cache), not the .state property, which raises
    on an empty KVCache; one bad attribute doesn't skip the rest."""
    out = []; seen = set()
    def walk(x, d):
        if d > 6 or x is None or id(x) in seen or isinstance(x, (nn.Module, str, bytes, int, float, bool, np.ndarray)): return
        seen.add(id(x))
        if isinstance(x, mx.array): out.append(x); return
        if isinstance(x, (list, tuple)):
            for y in x: walk(y, d + 1)
            return
        if isinstance(x, dict):
            for y in x.values(): walk(y, d + 1)
            return
        if hasattr(x, "update_and_fetch") or type(x).__module__.startswith("mlx_lm.models.cache"):
            for y in vars(x).values(): walk(y, d + 1)
    for k, v in list(vars(obj).items()):
        if v is getattr(obj, "lm", None) or v is getattr(obj, "tts", None): continue
        try: walk(v, 0)
        except Exception as exc: _settle_warn(k, exc)
    if not out: return
    try: mx.eval(*out)
    except Exception:
        for a in out:
            try: mx.eval(a)
            except Exception as exc: _settle_warn("eval", exc)


class LoRAWrap(nn.Module):
    """A LoRA delta on one linear layer that can be switched on per call (speaker on, thinker and turn judge off)."""
    def __init__(self, base, A, B_, scale, flag):
        super().__init__(); self.base = base; self.lora_a = A; self.lora_b = B_; self.scale = scale; self._flag = flag
    def __call__(self, x):
        y = self.base(x)
        if self._flag["on"]: y = y + (((x.astype(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T) * self.scale).astype(y.dtype)
        return y

def attach_lora(lm, path, flag):
    """path = a LoRA adapter in the layout vLLM loads (adapter_model.safetensors + adapter_config.json, keys base_model.model.language_model.model.layers.N...)"""
    cfg = json.load(open(os.path.join(path, "adapter_config.json"))); scale = cfg["lora_alpha"] / cfg["r"]; W = mx.load(os.path.join(path, "adapter_model.safetensors")); n = 0
    for k in [k for k in W if k.endswith(".lora_A.weight")]:
        parts = k[len("base_model.model."):-len(".lora_A.weight")].split("."); m = lm
        for p in parts[:-1]: m = m[int(p)] if p.isdigit() else getattr(m, p)
        setattr(m, parts[-1], LoRAWrap(getattr(m, parts[-1]), W[k].astype(mx.float16), W[k.replace(".lora_A.", ".lora_B.")].astype(mx.float16), scale, flag)); n += 1
    return n

# --- voice cloning ------------------------------------------------------------------------------------------------------------------
import soundfile as sf
def clone_voice(tts, enc_file, wav):
    from mlx_audio.tts.models.qwen3_tts.speaker_encoder import Qwen3TTSSpeakerEncoder
    from mlx_audio.tts.models.qwen3_tts.qwen3_tts import mel_spectrogram, check_array_shape_qwen3
    enc = Qwen3TTSSpeakerEncoder(tts.config.speaker_encoder_config); w = []
    for k, v in mx.load(enc_file).items():
        k = k[len("speaker_encoder."):]
        if ("conv" in k or k.startswith("fc")) and v.ndim == 3 and not check_array_shape_qwen3(v): v = mx.transpose(v, (0, 2, 1))
        w.append((k, v))
    enc.load_weights(w); enc.eval()
    a, sr = sf.read(wav, dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    if sr != 24000: a = np.interp(np.arange(0, len(a), sr / 24000), np.arange(len(a)), a).astype(np.float32)
    a = a[: 24000 * 12]
    mels = mel_spectrogram(mx.array(a), n_fft=1024, num_mels=128, sample_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000)
    if mels.ndim == 2: mels = mels[None]
    xv = enc(mels).reshape(-1); mx.eval(xv)
    tc = tts.config.talker_config; E = tts.talker.get_input_embeddings()
    rows = sorted(set(tc.spk_id.values()))
    W = E.weight; W[mx.array(rows)] = mx.broadcast_to(xv.astype(W.dtype)[None], (len(rows), W.shape[1])); E.weight = W; mx.eval(E.weight)
    return rows


class Brain:
    """The three parts of the model on MLX, used from ONE thread (the GPU worker). Same call surface as the first Mac engine, so Session and live.py are shared.
    One weight is turn judge, thinker and speaker. KV snapshots: system prompt (+ past turns) -> + the user's audio; the turn question and every clause of the reply branch from there."""
    def __init__(s, root, lang="en", voice="chelsie", sys_prompt=None):
        ex = lambda *p: next((x for x in p if os.path.exists(x)), p[0])
        s.lm, s.tok = lm_load(f"{root}/thinker_mlx"); s.lora = {"on": False}; lp = E_("SOPHON_SPEAK_LORA") or (f"{root}/speaker_lora" if os.path.isdir(f"{root}/speaker_lora") and TAGS else None)
        if lp: print("speaker LoRA:", attach_lora(s.lm, lp, s.lora), "modules from", lp, flush=True)
        s.ear, s.fe = load_ear(f"{root}/ear", mx.bfloat16); s.tts = tts_load(f"{root}/talker")
        if isinstance(voice, str) and os.path.isfile(voice):      # voice = a reference recording (3-12 s, one speaker): clone it
            clone_voice(s.tts, next(p for p in (f"{root}/speaker_encoder.safetensors", f"{HERE}/speaker_encoder.safetensors") if os.path.exists(p)), voice); voice = "chelsie"
        s.cw = open(ex(f"{root}/chat_template_cowork.jinja", f"{HERE}/chat_template_cowork.jinja", f"{HERE}/DuplexJev-27B/chat_template_cowork.jinja")).read()
        s.SYS = sys_prompt if (sys_prompt and not os.path.exists(sys_prompt)) else open(sys_prompt or ex(f"{root}/system_{lang}.txt", f"{root}/system_en.txt", f"{HERE}/system_en.txt")).read().strip()
        s.lang = lang; s.voice = voice; s.tts_lang = {"zh": "chinese", "de": "german"}.get(lang, "english"); s.FILL = FILL.get(lang, FILL["en"])   # tts_lang: a reply's default codec tag (tts_lang_of)
        s.AUD = s.tok.convert_tokens_to_ids("<|audio|>"); s.EOS = {s.tok.convert_tokens_to_ids("<|im_end|>"), s.tok.eos_token_id}; s.LID = [s.tok.encode(c, add_special_tokens=False)[0] for c in LET[:4]]
        U = s.U = {"role": "user", "content": "<|audio|>"}; S_ = {"role": "system", "content": s.SYS}
        s.sysc = make_prompt_cache(s.lm); s.fwd(s.sysc, s.enc(s.tpl([S_, U], add_generation_prompt=False).split("<|audio|>")[0]))
        q, opts = TURN_Q["zh"]; s.perm = perm_of("turn", opts); tq, to, ti, _, _ = TPL["zh"]
        qtxt = "\n\n" + "\n".join([tq.format(q=q), "", to] + [f"{LET[i]}. {opts[j]}" for i, j in enumerate(s.perm)] + ["", ti])
        s.turn_ids = s.enc(s.tpl([S_, {"role": "user", "content": "<|audio|>" + qtxt}], add_generation_prompt=True, enable_thinking=False).split("<|audio|>")[1])
        s.short_ids = s.enc(s.tpl([S_, {"role": "user", "content": "<|audio|>\n\n" + MINI_AB["zh"]}], add_generation_prompt=True, enable_thinking=False).split("<|audio|>")[1])
        tp = s.tpl([U], add_generation_prompt=True, enable_thinking=True).split("<|audio|>"); s.think_post = s.enc(tp[1]); s.thinkc = make_prompt_cache(s.lm); s.fwd(s.thinkc, s.enc(tp[0]))
        A_ = lambda r, c: {"role": "assistant", "reasoning": r, "content": c}
        x = s.tpl([S_, U, A_("[think-level: 1]\nXXXX …", "YYYY")], add_generation_prompt=False, enable_thinking=False, prefill_last=True).split("<|audio|>")[1]
        s.r_head = s.enc(x.split("XXXX")[0]); s.r_open = x.split("XXXX")[1].split("YYYY")[0]; s.r_closed = s.r_open.replace(" …", "")
        h1 = s.tpl([S_, U, {"role": "assistant", "content": "ZZZZ"}, U, A_("[think-level: 1]", "")], add_generation_prompt=False, enable_thinking=False, prefill_last=True).split("<|audio|>")[1].split("ZZZZ")
        h2 = s.tpl([U, {"role": "assistant", "content": "ZZZZ"}, U], add_generation_prompt=True, enable_thinking=True).split("<|audio|>")[1].split("ZZZZ")
        s.hs, s.ht = h1, h2; s.hsig = []; s.hS = s.cp(s.sysc); s.hT = s.cp(s.thinkc); s._embs = {}; s.A_key = None; s.th = None; s.sp = None; s.last_prefill = 0; s.timing = {}
    def tpl(s, msgs, **kw): return s.tok.apply_chat_template(msgs, chat_template=s.cw, tokenize=False, **kw)
    def enc(s, t): return s.tok.encode(t, add_special_tokens=False)
    def cp(s, cache):
        c = make_prompt_cache(s.lm)
        for a, b in zip(c, cache):
            a.state = _cp(b.state)
            try: a.meta_state = b.meta_state
            except Exception: pass
            if hasattr(b, "offset"): a.offset = b.offset
        return c
    def fwd(s, cache, ids, E=None):
        out = s.lm(mx.array([ids]), cache=cache, input_embeddings=E[None]) if E is not None else s.lm(mx.array([ids]), cache=cache)
        lg = out[0, -1]; mx.eval(lg); return lg
    def emb(s, key, a):
        if key not in s._embs:
            if len(s._embs) > 40: s._embs.clear()
            e, _ = embed_audio(s.ear, s.fe, a); s._embs[key] = e.astype(mx.bfloat16)
        return s._embs[key]
    def _ctx(s, history):
        """snapshots holding the system prompt and the past turns (user audio + what the assistant said), for the speaker and for the thinker"""
        H = list(history)[-HIST_TURNS:]; sig = [(h["ukey"], h.get("a_text") or "") for h in H]
        if sig[: len(s.hsig)] == s.hsig: start = len(s.hsig)
        else: s.hS, s.hT = s.cp(s.sysc), s.cp(s.thinkc); start = 0
        for h in H[start:]:
            if isinstance(h["user"], str): e = None; ids = s.enc(h["user"])          # a typed turn
            else: e = s.emb(h["ukey"], h["user"]); ids = [s.AUD] * e.shape[0]
            t = h.get("a_text") or ""
            s.fwd(s.hS, ids, e); s.fwd(s.hS, s.enc(s.hs[0] + t + s.hs[1])); s.fwd(s.hT, ids, e); s.fwd(s.hT, s.enc(s.ht[0] + t + s.ht[1]))
        s.hsig = sig
    def hear(s, a, history=(), key=None):
        """ear + prefill of the audio on top of the history snapshot: everything else branches from here"""
        t = time.time(); key = key or uuid.uuid4().hex; s._ctx(history)
        if isinstance(a, str): e = None; s.uids = s.enc(a); s.e = None; s.A = s.cp(s.hS); s.fwd(s.A, s.uids); n = len(s.uids)      # a typed turn
        else: e = s.emb(key, a); s.e = e; s.A = s.cp(s.hS); s.fwd(s.A, [s.AUD] * e.shape[0], e); n = int(e.shape[0])
        s.A_key = key; s.sp = None; s.th = None; s.last_prefill = n; s.timing = {"hear_s": round(time.time() - t, 3)}
    def turn(s):
        lg = s.fwd(s.cp(s.A), s.turn_ids); z = np.array(lg[mx.array(s.LID)].astype(mx.float32)); z = np.exp(z - z.max()); z /= z.sum(); return float(z[s.perm.index(0)]), float(z[s.perm.index(2)])
    def turn_short(s):
        lg = s.fwd(s.cp(s.A), s.short_ids); z = np.array(lg[mx.array(s.LID[:2])].astype(mx.float32)); z = np.exp(z - z.max()); z /= z.sum(); return float(z[0])
    # --- the call surface Session uses ---------------------------------------------------------------------------------------------------------
    def prep(s, history, user):
        if s.A_key != user[0]: s.hear(user[1], history, user[0])
        return s.last_prefill
    def turn_p(s, history, user, said, cancel=None, full=False):
        """(P(finished), P(backchannel)). The short two-option question by default; the four-option one right after a barge-in, where "just a backchannel" matters."""
        if s.A_key != user[0]: s.hear(user[1], history, user[0])
        if cancel is not None and cancel(): return None, None
        return s.turn() if full else (s.turn_short(), 0.0)
    def warmup(s):
        a = np.zeros(SR, np.float32); s.hear(a, [], "warm"); s.turn(); s.turn_short(); s.think_start(); s.think_step(4); s.speak("[think-level: 1]", "", 4)
        for _ in s.tts.generate(text="Hello.", voice=s.voice, lang_code=s.tts_lang, stream=True, streaming_interval=STREAM_S, max_tokens=60): pass
        if CHARSTREAM:
            st = StreamTTS(s.tts, s.voice, s.tts_lang); st.open(); st.push("Hello there.")
            for _ in st.finish(): pass
        s.A_key = None; s._embs.clear()
    def reply(s, history, user, emit, cancelled, said="", max_tok=None):
        if s.A_key != user[0]: s.hear(user[1], history, user[0])
        s.A_key = None; au = []
        def em(a): au.append(a); emit(a)
        info = s._reply(time.time(), em, cancelled, said); s.info = info
        return info["reply"], (np.concatenate(au) if au else None)
    # --- thinker -------------------------------------------------------------------------------------------------------------------------------
    def think_start(s):
        s.T = s.cp(s.hT); s.fwd(s.T, s.uids) if s.e is None else s.fwd(s.T, [s.AUD] * s.e.shape[0], s.e); s.tlg = s.fwd(s.T, s.think_post); s.ttok = []; s.th = dict(text="", ntok=0, closed=False, done=False, cut=False)
        s.Rc = s.cp(s.A); s.fwd(s.Rc, s.r_head); s.rn = 0     # the speaker's view of the thought: extended in batches with the thinker's own tokens, never recomputed
    def think_step(s, n):
        th = s.th
        for _ in range(n):
            if th["done"] or th["closed"]: return
            t = int(mx.argmax(s.tlg))
            if t in s.EOS: th["done"] = True; th["t_done"] = time.time(); return
            s.ttok.append(t); th["ntok"] += 1; txt = s.tok.decode(s.ttok)
            if "</think>" in txt: th["closed"] = th["done"] = True; th["text"] = txt.split("</think>")[0].replace("<think>", "").strip(); th["t_done"] = time.time(); return
            th["text"] = txt.replace("<think>", "").strip()
            if th["ntok"] >= BUD:   # budget used up: commit to an answer (same closing line as the gateway)
                lg = s.fwd(s.T, s.enc(CL)); out = []
                for _ in range(24):
                    t = int(mx.argmax(lg))
                    if t in s.EOS: break
                    out.append(t); c = s.tok.decode(out)
                    if "\n" in c.strip() or "</think>" in c: break
                    lg = s.fwd(s.T, [t])
                c = s.tok.decode(out).split("</think>")[0].strip().split("\n")[0] or "unknown"; th["text"] += CL + " " + c; th["cut"] = th["done"] = True; th["t_done"] = time.time(); return
            s.tlg = s.fwd(s.T, [t])
    def tb(s):
        t = s.th["text"]; return "[think-level: 1]" + ("\n" + t + ("" if (s.th["done"] or s.th["closed"]) else " …") if t else "")
    # --- speaker -------------------------------------------------------------------------------------------------------------------------------
    def speak(s, reasoning, said, max_new, go_on=False):
        s.lora["on"] = True       # the speaker-only LoRA (if one is attached) is active for these forwards only
        try: return s._speak(reasoning, said, max_new, go_on)
        finally: s.lora["on"] = False
    def _speak(s, reasoning, said, max_new, go_on=False):
        """next clause of the reply, given the thought so far and what has been said. Continues the previous KV state when nothing before it changed."""
        if s.sp and s.sp["r"] == reasoning and s.sp["said"] == said: c, lg = s.sp["c"], s.sp["lg"]
        elif s.th is not None and s.th["text"] and not s.th["cut"] and reasoning == s.tb():
            fin = s.th["done"] or s.th["closed"]; n = len(s.ttok) - (1 if s.th["closed"] else 0); new = s.ttok[s.rn:n]
            if new: s.fwd(s.Rc, new); s.rn = n
            c = s.cp(s.Rc); lg = s.fwd(c, s.enc((s.r_closed if fin else s.r_open) + said))
        else:
            post = s.tpl([{"role": "system", "content": s.SYS}, s.U, {"role": "assistant", "reasoning": reasoning, "content": said}], add_generation_prompt=False, enable_thinking=False, prefill_last=True).split("<|audio|>")[-1]
            c = s.cp(s.A); lg = s.fwd(c, s.enc(post))
        out = []; eos = False; txt = ""
        for _ in range(max_new):
            t = int(mx.argmax(lg))
            if t in s.EOS and go_on and not out:     # the reply may not end here (it would end on a "let me ..." filler): take the best token that is not an end token
                l2 = np.array(lg.astype(mx.float32)).reshape(-1); l2[list(s.EOS)] = -1e9; t = int(l2.argmax())
            if t in s.EOS: eos = True; break
            out.append(t); lg = s.fwd(c, [t]); txt = s.tok.decode(out)
            if len(txt.strip()) >= 2 and CUT.search(txt, len(txt) - len(txt.lstrip()) + 1): break
        m = CUT.search(txt, len(txt) - len(txt.lstrip()) + 1) if len(txt.strip()) >= 2 else None; whole = True
        if m and m.end() < len(txt): txt = txt[: m.end()]; eos = False; whole = False
        s.sp = dict(c=c, lg=lg, r=reasoning, said=said + txt) if (whole and not eos) else None
        return txt, eos
    def _reply(s, T0, emit, cancelled=lambda: False, said=""):
        """gateway.run_reply on one GPU: the thinker advances while audio is already queued for the listener. Returns the timeline."""
        info = {}; buf_end = None; first = None; ncl = 0; started = False; fill = 0; held = False; nend = 0; pre = None; th = None; lastfill = False; goon = False; sr = s.tts.sample_rate; s.th = None
        tdone = lambda: th is not None and (th["done"] or th["closed"])
        st = StreamTTS(s.tts, s.voice, s.tts_lang, temperature=0.7, chunk_s=STREAM_S) if CHARSTREAM else None; seg = {"n": 0, "segs": 0}
        ahead = lambda: (buf_end - time.time()) if buf_end else 0.0
        tl = s.tts_lang; tags = []          # codec tag of the latest segment: starts at the load language, then sticky within the reply
        def tag():
            """the open segment's codec tag, from its own text, set just before its prefill (by then a later segment holds its whole
            sentence; the streamed first one holds its first clause)"""
            nonlocal tl
            if st is not None and not st.started: tl = tts_lang_of(st.text, tl); st.lang = tl
        def play(gen):
            nonlocal buf_end, first
            for a in gen:
                if cancelled(): break
                now = time.time()
                if first is None: first = now
                buf_end = max(now, buf_end or now) + len(a) / sr; emit(a)
        def seg_close():
            if st is not None and st.open_: tag(); play(st.finish(ahead)); seg["n"] = 0; tags.append(tl)
        def wait_think(max_s):
            seg_close()
            t = time.time()
            while not tdone() and time.time() - t < max_s and not cancelled(): s.think_step(TCHUNK)
            return round(time.time() - t, 2)
        for i in range(80):
            if cancelled(): break
            if i >= 1 and th is None: s.think_start(); th = s.th          # the thinker starts as soon as the first clause is on its way to the listener
            if i > 0:
                while buf_end is not None and buf_end - time.time() > LEAD and not tdone() and not cancelled(): s.think_step(TCHUNK)
            rs = s.tb() if th is not None else "[think-level: 1]"
            if pre: ftxt, _ = s.speak(rs, said + pre, 30); txt = pre + ftxt; eos = False; pre = None
            else: txt, eos = s.speak(rs, said, 60)
            if not txt.strip() and lastfill and not goon and (tdone() or nend >= 2):      # the last thing said was a filler ("let me ..."): the answer must still come
                goon = True; info["go_on"] = 1; txt, eos = s.speak(rs, said, 60, True)
            isfill = False
            if not txt.strip():
                if started and not tdone() and nend < 2: nend = 2; info["endwait_s"] = wait_think(END_MAX); continue
                break
            if not held and not tdone() and concl(txt):
                if th is None: s.think_start(); th = s.th      # a conclusion already in the first clause: the thinker starts now
                if fill < len(s.FILL):
                    ftxt, _ = s.speak(s.tb(), said + s.FILL[fill], 30); txt = s.FILL[fill] + ftxt; eos = False; fill += 1
                    if concl(txt): continue
                    isfill = True
                else: held = True; info["held_s"] = wait_think(HOLD_MAX); continue
            started = True; said += txt; ncl += 1; lastfill = isfill; spoken = re.sub(r"[*#_`~]" if TAGS else r"[*#_`~>]", "", txt).strip()   # with sound tags on, <strong> and [laughter] go to the talker as written
            if spoken and not cancelled() and st is not None:
                raw = re.sub(r"[*#_`~]" if TAGS else r"[*#_`~>]", "", txt)
                if not st.open_: st.open(); seg["segs"] += 1; raw = raw.lstrip()
                st.push(raw); seg["n"] += len(raw)
                # Qwen3-TTS streaming must not run on padding while text is still coming (it starts inventing words), so a sentence is
                # synthesised in one go once it is complete: commas no longer restart the voice, full stops do (where people pause anyway).
                # Only the very first sentence is streamed while it is being written, for the first-audio latency.
                if re.search(r"[.!?。！？]\W*$", raw) or (SEG_MAX > 0 and seg["n"] >= SEG_MAX): seg_close()
                elif first is None: tag(); play(st.run(ahead, TTS_AHEAD))
            elif spoken and not cancelled():
                d = 0.0
                tl = tts_lang_of(spoken, tl); tags.append(tl)
                for r in s.tts.generate(text=spoken, voice=s.voice, lang_code=tl, stream=True, streaming_interval=STREAM_S, temperature=0.7, max_tokens=1500):
                    if cancelled(): break
                    a = np.array(r.audio)
                    if first is None: first = time.time()
                    d += len(a) / sr; emit(a)
                now = time.time(); buf_end = max(now, buf_end or now) + d
            if CONC.search(txt) and "t_answer" not in info: info["t_answer"] = round((buf_end or time.time()) - T0, 2)
            if eos and not tdone() and nend < 2 and len(said) < 2500 and th is not None:
                nend += 1
                if nend == 1: pre = s.FILL[0]
                else: info["endwait_s"] = wait_think(END_MAX)
                continue
            if eos or len(said) > 2500: break
        if not cancelled(): seg_close()
        th = th or dict(ntok=0, cut=False, text="")
        info["tts_langs"] = tags            # one codec tag per synthesized segment (per clause without CHARSTREAM)
        info.update(first_audio=round(first - T0, 3) if first else None, segments=seg["segs"], clauses=ncl, nend=nend, fill=fill, thought_tokens=th["ntok"], cut=th["cut"], t_thought_done=round(th["t_done"] - T0, 2) if th.get("t_done") else None,
                    t_reply_done=round(time.time() - T0, 2), t_playback_end=round((buf_end or time.time()) - T0, 2), reply=said, thought=th["text"][-600:]); return info


class Session:
    """One conversation = the plugin's SophonBuffer logic: energy VAD on 20 ms frames, turn questions at 0.2/0.35/0.5/0.8/1.3/2.0 s of silence
    (thresholds 0.95..0.25), fallback at 2 s, merge-and-abort when the user resumes within 2 s of a reply, barge-in cuts the reply and the history."""

    def __init__(self, brain, play, log=print, speaker=None, speaker_thr=0.5, dump_dir=None):
        self.dump_dir = dump_dir
        self.spk = speaker; self.spk_thr = speaker_thr; self.owner = None; self.owner_n = 0; self.uid = 0; self.spk_uid = -1
        self.bystander = False; self.quiet_ms = 0
        self.b = brain; self.play = play; self.log = log; self.jobs = queue.Queue(); self.lock = threading.Lock()
        self.history = []; self.last_said = ""; self.noise = 0.003; self.floor = collections.deque(maxlen=200); self.floor_n = 0; self.gen = 0; self.sgen = 0; self._reset()
        self.far_hist = collections.deque([0.0] * 10, maxlen=10); self.played_s = 0.0; self.cut = None
        self.pre = bytearray(); self.prev_user = None; self.t_reply = 0.0; self.reply = None; self.events = []
        threading.Thread(target=self._worker, daemon=True).start()
        if speaker is not None:
            self.spk_q = queue.Queue(); threading.Thread(target=self._speaker_worker, daemon=True).start()

    def _speaker_worker(self):
        """Compares the voice of the utterance in progress with the owner's, off the model worker's thread (which may be busy for
        seconds with a reply). The first voice heard after connecting is the owner's; it is the one that said the wake word."""
        while True:
            uid, audio = self.spk_q.get()
            try:
                e = self.spk.embed(audio)
                if e is None: continue
                with self.lock:
                    if uid != self.uid: continue
                    if self.owner is None:
                        self.owner = e.copy(); self.owner_n = 1; self.ev("owner_enrolled", speech_s=round(len(audio) / SR, 2)); continue
                    o = self.owner / np.linalg.norm(self.owner); score = float(e @ o); mine = score >= self.spk_thr
                    self.ev("speaker", score=round(score, 3), owner=mine)
                    if self.dump_dir:
                        import wave; os.makedirs(self.dump_dir, exist_ok=True)
                        with wave.open(os.path.join(self.dump_dir, f"{time.strftime('%H%M%S')}-{score:.2f}-{'owner' if mine else 'other'}.wav"), "wb") as w:
                            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
                    if mine:
                        if self.owner_n < OWNER_N: self.owner = self.owner + e; self.owner_n += 1     # the voice model improves with more of the owner's speech
                    else: self._bystander()
            except Exception as ex:
                self.ev("speaker_error", error=repr(ex))

    def _bystander(self):
        """The speech in progress is not the owner's: drop it, and put back the reply it cut off. Input stays ignored until the room has
        been quiet for BYSTANDER_QUIET_MS, so continuous speech (a television) does not start it again a moment later."""
        self.bystander = True; self.quiet_ms = 0; self.ev("bystander")
        if self.cut is not None: self._resume()
        else: self._reset()

    def _reset(self):
        self.utt = bytearray(); self.voiced = 0; self.speech_ms = 0; self.silence_ms = 0; self.next_check = 0; self.gen += 1
        self.inflight = False; self.pending = False; self.t_sil = 0.0; self.p_last = -1.0; self.pb_last = 0.0; self.max_pf = 0.0

    def ev(self, name, **kw):
        kw = {"ev": name, "t": round(time.time(), 3), **kw}; self.events.append(kw); self.log(json.dumps(kw, ensure_ascii=False))

    def _worker(self):
        while True:
            kind, arg = self.jobs.get()
            if kind == "stop": return
            try:
                if kind == "check" and arg[7] != self.sgen:
                    continue                                       # the user spoke again or a reply already started: this check is stale, skip it
                if kind == "check":
                    k, audio, said, gen, thr, idx, t_sil, sg = arg
                    t = time.time()
                    if SHARED: pf, pb = self.b.turn_p(list(self.history), (k, audio), said, cancel=lambda: sg != self.sgen,
                                                      full=self.cut is not None and time.time() - self.cut["t"] < BC_WINDOW + FALLBACK_S)
                    else: pf, pb = self.b.turn_check(k, audio, said)
                    if pf is None:
                        with self.lock: self.inflight = False if self.inflight == k else self.inflight
                        self.ev("turn_check_dropped", n=idx, tokens=self.b.last_prefill, sec=round(time.time() - t, 3)); continue
                    with self.lock:
                        stale = gen != self.gen; self.inflight = False if self.inflight == k else self.inflight
                        r = self.reply
                        if stale and sg == self.sgen and r is not None and not r.get("started") and r.get("sgen") == sg:
                            r["ukey"], r["user"] = k, audio      # a reply was queued meanwhile (fallback): let it reuse this question's prefill
                        if not stale:
                            sil = time.time() - t_sil
                            # the answer arrives later than on the server: judge it with the threshold for the silence we are at NOW,
                            # and keep it, so that later check points with a lower threshold can still accept it without recomputing
                            thr = min(thr, THRS[max([0] + [i for i, c in enumerate(CHECKS) if c <= sil])]); self.p_last = pf
                            self.ckey = k; self.caudio = audio; self.cgen = gen; self.pb_last = pb; self.max_pf = max(self.max_pf, pf)
                            if self._is_bc(pf, pb): self.pending = "resume"
                            elif pf >= thr: self.pending = True
                    self.ev("turn_check", n=idx, p_finished=round(pf, 3), p_backchannel=round(pb, 3), thr=thr, sec=round(time.time() - t, 3),
                            after_silence_s=round(time.time() - t_sil, 3), stale=stale, decision="reply" if (pf >= thr and not stale) else "wait")
                elif kind == "prep":
                    k, audio, gen = arg
                    if gen == self.gen:
                        t = time.time(); n = self.b.prep(list(self.history), (k, audio)); self.ev("prep", tokens=self.b.last_prefill, sec=round(time.time() - t, 3))
                elif kind == "ctx":
                    t = time.time(); self.b._ctx(list(self.history)); self.ev("history_ready", sec=round(time.time() - t, 3), turns=len(self.history))   # while the user listens: next turn starts from a ready snapshot
                elif kind == "reply":
                    self._run_reply(arg); self.jobs.put(("ctx", 0))
                elif kind == "resume":
                    self._run_resume(arg)
            except Exception as exc:  # noqa: BLE001
                import traceback; self.ev("error", where=kind, err=repr(exc)[:300], tb=traceback.format_exc()[-800:])
            finally:
                settle(self.b)

    def _run_reply(self, r):
        t0 = time.time()
        with self.lock: r["started"] = True

        def emit(a):
            if r["cancel"]: return
            if r["t_out"] is None:
                r["t_out"] = time.time(); self.ev("first_audio", after_silence_s=round(r["t_out"] - r["t_sil"], 3), prefill_tok=self.b.last_prefill, since_start=round(r["t_out"] - t0, 3), **self.b.timing)
            r["gen_s"] += len(a) / 24000; self.play(a)

        text, a24 = self.b.reply(self.history, (r["ukey"], r["user"]), emit, lambda: r["cancel"])
        r["text"] = text; r["a16"] = resample(a24, 24000, SR) if a24 is not None else None; r["done"] = True
        with self.lock:
            if not r["cancel"]:
                self._commit(r, r["a16"], text); self.last_said = text
            elif r.get("cut") is not None and r.get("entry") is None:      # barged in while still generating: keep what was actually heard
                played, frac = r["cut"]; said = text[: int(len(text) * frac)]
                a16 = r["a16"][: int(played * SR)] if r["a16"] is not None and played > 0.5 else None
                if said or a16 is not None: self._commit(r, a16, said + "……（被用户打断）")
                self.last_said = said
        self.ev("reply_done", text=text, audio_s=round(r["gen_s"], 2), cancelled=r["cancel"], sec=round(time.time() - t0, 2), hist=len(self.history))

    def _is_bc(self, pf, pb, extra=0.0):
        """The user only back-channelled ("mm-hmm", "yeah") right after cutting a reply: continue that reply instead of answering."""
        c = self.cut
        return (BC_RESUME and c is not None and c["r"].get("entry") is not None and time.time() - c["t"] < BC_WINDOW + extra
                and self.speech_ms < 1500 and pb >= BC_THR and pb > pf)

    def _run_resume(self, r):
        t0 = time.time(); r["started"] = True; r0 = r["resume"]; e = r0["entry"]
        said = e["a_text"].replace("……（被用户打断）", "")
        def emit(a):
            if r["cancel"]: return
            if r["t_out"] is None:
                r["t_out"] = time.time(); self.ev("first_audio", after_silence_s=round(r["t_out"] - r["t_sil"], 3), prefill_tok=self.b.last_prefill, resume=True)
            r["gen_s"] += len(a) / 24000; self.play(a)
        hist = [h for h in self.history if h is not e]
        text, a24 = self.b.reply(hist, (e["ukey"], e["user"]), emit, lambda: r["cancel"], said=said)
        r["text"] = text; r["done"] = True
        with self.lock:
            if any(h is e for h in self.history):    # identity: entries hold numpy arrays, == would compare them
                full = said + text
                if r["cancel"] and r.get("cut") is not None: full = said + text[: int(len(text) * r["cut"][1])] + "……（被用户打断）"
                e["a_text"] = full; e["a_audio"] = None; r["entry"] = e
        self.ev("reply_done", text=text, resumed_from=said[-30:], cancelled=r["cancel"], sec=round(time.time() - t0, 2), hist=len(self.history))

    def _commit(self, r, a16, text):
        e = {"user": r["user"], "ukey": r["ukey"], "a_audio": a16, "akey": uuid.uuid4().hex, "a_text": text}
        r["entry"] = e; self.history.append(e)
        while len(self.history) > HIST_TURNS or sum((0 if isinstance(h["user"], str) else len(h["user"])) + (len(h["a_audio"]) if h["a_audio"] is not None else 0) for h in self.history) / SR > HIST_SEC:
            self.history.pop(0)

    def feed(self, f, far=None):
        """Call every 20 ms with 320 float32 samples (16 kHz mono), after echo cancellation; far = what the speaker played in those 20 ms.
        While the speaker plays, what is left of its echo must not count as the user speaking: the speech threshold follows the
        loudness of the last 200 ms of playback (higher during the first seconds, while the echo canceller is still adapting)."""
        f = np.asarray(f, np.float32); r = float(np.sqrt(np.mean(f * f))); fb = f.tobytes()
        if far is not None:
            fr = float(np.sqrt(np.mean(np.square(far, dtype=np.float32)))); self.far_hist.append(fr)
            if fr > 1e-3: self.played_s += 0.02
        with self.lock:
            k = ECHO_K_START if self.played_s < ECHO_ADAPT_S else ECHO_K
            # ambient floor: the quietest tenth of the last 4 s, speech or not. The estimate below only moves while nobody
            # is speaking, so a room louder than the fixed threshold would otherwise read as one endless utterance.
            self.floor.append(r); self.floor_n += 1
            if self.floor_n % 25 == 0 and len(self.floor) == self.floor.maxlen:
                self.noise = max(self.noise, min(sorted(self.floor)[len(self.floor) // 10], NOISE_CAP))
            thr = max(0.012, self.noise * 3.5, k * max(self.far_hist))
            if self.bystander:
                self.quiet_ms = 0 if r > thr else self.quiet_ms + 20
                if self.quiet_ms >= BYSTANDER_QUIET_MS: self.bystander = False; self.voiced = 0
                return
            if self.speech_ms == 0:
                self.pre.extend(fb)
                if len(self.pre) > int(0.6 * SR) * 4: del self.pre[: len(self.pre) - int(0.6 * SR) * 4]
                if r > thr:
                    self.voiced += 20
                    if self.voiced >= 100: self._onset()
                else:
                    self.voiced = 0; self.noise = 0.98 * self.noise + 0.02 * min(r, 0.05)
            else:
                self.utt.extend(fb)
                if r > thr:
                    if self.silence_ms > 0: self.gen += 1; self.sgen += 1; self.inflight = False; self.pending = False; self.p_last = -1.0
                    self.speech_ms += 20; self.silence_ms = 0; self.next_check = 0
                else:
                    if self.silence_ms == 0: self.t_sil = time.time()
                    self.silence_ms += 20
            if self.spk is not None and self.spk_uid != self.uid and self.speech_ms >= SPK_CHECK_MS:
                self.spk_uid = self.uid; self.spk_q.put((self.uid, np.frombuffer(bytes(self.utt), np.float32).copy()))
            if self.speech_ms < 120: return
            if SHARED:
                # an earlier answer for this pause meets the (lower) threshold of the check point we have reached: reply, no new compute
                if not self.pending and self.p_last >= 0 and self.cgen == self.gen:
                    i = max([0] + [j for j, c in enumerate(CHECKS) if self.silence_ms >= c * 1000])
                    if self.p_last >= THRS[i]: self.pending = True; self.ev("accept_later", p=round(self.p_last, 3), thr=THRS[i])
                start = FIRST_MS if self.next_check == 0 else CHECKS[max(self.next_check, 3)] * 1000 if self.next_check < len(CHECKS) else 1e9
                if not self.inflight and not self.pending and self.speech_ms >= 300 and self.silence_ms >= start and (self.next_check == 0 or (self.p_last < THRS[4] and self.silence_ms + RECHECK_MS <= FALLBACK_S * 1000)):
                    # first question as soon as the pause starts (prefill + question in one pass); one re-check with the longer audio from 0.8 s
                    self.next_check = 1 if self.next_check == 0 else max(self.next_check + 1, 4)
                    while self.next_check < len(CHECKS) and self.silence_ms >= CHECKS[self.next_check] * 1000: self.next_check += 1
                    key, audio = uuid.uuid4().hex, np.frombuffer(bytes(self.utt), np.float32).copy(); self.inflight = key   # id of the question in flight
                    self.jobs.put(("check", (key, audio, self.last_said, self.gen, THRS[max(0, self.next_check - 1)], self.next_check, self.t_sil, self.sgen)))
            elif not self.inflight and not self.pending and self.next_check < len(CHECKS) and self.silence_ms >= CHECKS[self.next_check] * 1000:
                thr_ = THRS[self.next_check]; self.next_check += 1
                key, audio = uuid.uuid4().hex, np.frombuffer(bytes(self.utt), np.float32).copy(); self.inflight = key
                self.ckey = key; self.caudio = audio; self.cgen = self.gen
                self.jobs.put(("check", (key, audio, self.last_said, self.gen, thr_, self.next_check, self.t_sil, self.sgen)))
            if self.silence_ms >= FALLBACK_S * 1000 and not self.pending:
                self.pending = "resume" if self._is_bc(self.max_pf, self.pb_last, extra=FALLBACK_S) else True; self.ev("fallback")
            if self.pending == "resume": self._resume(); return
            if self.pending:
                if SHARED and getattr(self, "cgen", None) == self.gen: ukey, user = self.ckey, self.caudio     # reply from the audio the last check heard (cached)
                else: ukey, user = uuid.uuid4().hex, np.frombuffer(bytes(self.utt), np.float32).copy()
                r = {"user": user, "ukey": ukey, "cancel": False, "done": False, "gen_s": 0.0, "t_sil": self.t_sil, "t_out": None, "sgen": self.sgen}
                self.ev("reply_start", user_s=round(len(user) / SR, 2), after_silence_s=round(time.time() - self.t_sil, 3))
                self.reply = r; self.prev_user = user; self.t_reply = time.time(); self._reset(); self.jobs.put(("reply", r))

    def type_text(self, text):
        """A typed message: answered at once like a spoken turn (whatever is playing stops); it stays in the history as text."""
        text = " ".join((text or "").split())
        if not text: return
        with self.lock:
            r0 = self.reply
            if r0 is not None and not r0["cancel"] and not (r0["done"] and r0["t_out"] is not None and time.time() - r0["t_out"] - 0.25 >= r0["gen_s"] - 0.3):
                r0["cancel"] = True; self.play(None)
                if r0["t_out"] is not None and r0.get("entry") is None:      # still generating: keep what was heard, as a barge-in does
                    played = max(0.0, time.time() - r0["t_out"] - 0.25); r0["cut"] = (played, max(0.0, min(1.0, played / max(r0["gen_s"], 1e-3))))
            self.sgen += 1; self.cut = None; self._reset()
            r = {"user": text, "ukey": uuid.uuid4().hex, "cancel": False, "done": False, "gen_s": 0.0, "t_sil": time.time(), "t_out": None, "sgen": self.sgen}
            self.ev("reply_start", user_text=text[:120], after_silence_s=0.0)
            self.reply = r; self.prev_user = None; self.t_reply = time.time(); self.jobs.put(("reply", r))

    def _resume(self):
        """Continue the reply that speech cut off (a backchannel, or a bystander)."""
        cut = self.cut; self.cut = None; r0 = cut["r"]
        r = {"resume": r0, "cancel": False, "done": False, "gen_s": 0.0, "t_sil": self.t_sil, "t_out": None, "sgen": self.sgen,
             "user": None, "ukey": None}
        self.ev("resume_start", after_silence_s=round(time.time() - self.t_sil, 3), p_backchannel=round(self.pb_last, 3))
        self.reply = r; self.prev_user = None; self.t_reply = time.time(); self._reset(); self.jobs.put(("resume", r))

    def _onset(self):
        r = self.reply; now = time.time(); self.sgen += 1; self.uid += 1
        if r is not None and not r["cancel"] and not (r["done"] and r["t_out"] is not None and now - r["t_out"] - 0.25 >= r["gen_s"] - 0.3):
            if self.prev_user is not None and now - self.t_reply < MERGE_WINDOW:
                # user resumed right after we started replying: we cut in too early -> abort that reply and merge the speech into this turn
                r["cancel"] = True; self.play(None); self.utt.extend(self.prev_user.tobytes())
                if r.get("entry") is not None: self.history = [h for h in self.history if h is not r["entry"]]   # by identity (entries hold arrays)
                self.ev("merge_abort", since_reply_s=round(now - self.t_reply, 2))
            elif r["t_out"] is not None and r.get("resume") is not None:
                # cut again while continuing a reply: keep the original history entry; _run_resume writes what was actually said into it
                played = max(0.0, now - r["t_out"] - 0.25); r["cancel"] = True; self.play(None)
                r["cut"] = (played, max(0.0, min(1.0, played / max(r["gen_s"], 1e-3)))); self.cut = {"t": now, "r": r["resume"]}
                self.ev("barge_in", played_s=round(played, 2), said="", resumed=True)
            elif r["t_out"] is not None:
                played = now - r["t_out"] - 0.25
                r["cancel"] = True; self.play(None)
                txt = r.get("text") or ""; said = txt[: int(len(txt) * max(0.0, min(1.0, played / max(r["gen_s"], 1e-3))))]
                if r.get("entry") is not None: self.history = [h for h in self.history if h is not r["entry"]]   # by identity (entries hold arrays)
                r["cut"] = (max(played, 0.0), max(0.0, min(1.0, played / max(r["gen_s"], 1e-3))))
                if r["done"]:
                    a16 = r.get("a16"); a16 = a16[: int(max(played, 0) * SR)] if a16 is not None and played > 0.5 else None
                    self._commit(r, a16, said + "……（被用户打断）")
                self.last_said = said; self.ev("barge_in", played_s=round(played, 2), said=said)
                self.cut = {"t": now, "r": r}                       # what was said is known once the reply has finished generating
        self.prev_user = None
        self.utt.extend(self.pre); self.pre.clear(); self.speech_ms = self.voiced; self.silence_ms = 0; self.next_check = 0

"""Sophon-Realtime v2 engine (unified 12-15: the online v2 gateway, the Live / harness backend and the open package's gateway in one file;
turn-taking in ../core/turn.py).
Client tools: session.update tools -> the thinker may call them; {"type": "tool_call"} out, {"type": "tool_result", call_id, output, final?} in.
  final=false (a progress update) does not close the call; DIRECT_TOOLS (default "delegate"): the result is already the answer and is said at once.
  Tool mode: until the thought is complete, clauses that claim "no real-time data" or state numbers are held; after a call the reply goes quiet
  until the result (TWAIT), and the answer comes as a new response. TOOLS_ASYNC=1: a direct call is handed off, its result is said whenever it comes.
session.say {text}: said verbatim in the session voice after the audio already queued (long texts in sentence groups); the user speaking over it stops it.
session.note {text}: a silent note for the model (added to the system prompt of the next replies).
SGLang-Omni /v1/realtime forms are taken too (12-19, so one client, e.g. SGLive, runs on both): see sglang_event().
Optional switches, all off by default: SIDE_GATE (backchannels / side talk neither stop a reply nor get answered; needs TURN_QV=3), META_CUT,
PAD_MAX (drop the talker's tail silence beyond this many seconds).

Sophon-Realtime v2 gateway (zero-delay "think while speaking" on one DuplexJev-27B weight).

One process per deployment. It talks to
  (1) a plain vLLM server holding ONE DuplexJev-27B weight: turn-taking questions, the thinker and the speaker are all requests to that server;
  (2) a vLLM-Omni server holding Sophon-TTS-Flash, through its streaming-text websocket (/v1/audio/speech/stream).
It serves ws /v1/realtime (a subset of the OpenAI Realtime events) and GET /health.

Client -> server:  session.update {session: {instructions?, extra_body: {language: "en"|"zh", think_instructions?}}}  (think_instructions: the thinker's own system prompt; unset = same as instructions)
                   extra_body.engine (12-18, optional, per session; unset keys keep the env setting): {long_hold, twait, fallback, vad_k: seconds / factor;
                   direct_tools: [names]; fill_once, fill_hist, meta_cut, dedupe: bool}
POST /v1/chat/completions with model "sophon-v2-executor" (RAW_MODELS) or "raw": true: plain chat straight to the thinker (images ok, text out, thinking off
                   unless chat_template_kwargs.enable_thinking) -- one call per agent step, e.g. an executor reading a screenshot.
                   input_audio_buffer.append {audio: base64, format: "pcm16" (default) | "pcm_f32le"}   16 kHz mono, send continuously (silence included)
                   input_image_buffer.append {image: base64 JPEG/PNG or data URL}   vision: the newest picture is shown with what the user says next
                       (also accepted: "video_frames": [base64 JPEG] inside input_audio_buffer.append, about 1 frame/s for a camera); a frame counts
                       for VIS_TTL seconds (default 10); input_image_buffer.clear drops it
Server -> client:  session.updated, input_audio_buffer.speech_started, response.created, response.output_text.delta,
                   response.output_audio.delta (base64 pcm16, 24 kHz mono), response.output_audio.done, response.done {response: {status}}

Turn-taking: 20 ms energy VAD; at TURN_CHECKS seconds of silence the model itself is asked whether the user has finished (released when P >= TURN_THRS); FALLBACK seconds of silence always releases.
A reply is prepared from SPEC_AT s of silence and released when the turn is judged finished; user speech during a reply stops it (barge-in).
Reply: the thinker streams its thought while the speaker writes clause by clause, each clause seeing the thought that has really arrived, paced by the playback clock (LEAD s ahead).

Environment (defaults in brackets): LLM [http://127.0.0.1:8001] LLM_MODEL [sophon-thinker] TTS [ws://127.0.0.1:8002/v1/audio/speech/stream] VOICE [chelsie] PORT [8000]
  SYSF [prompts/system_en.txt] SYS_ZH (text) LOG (jsonl path; unset = no log) TH [2 = think on every turn; <=1 = ask the model first, think when P(no thinking) < TH]
  BUDGET [1600] LEAD [1.2] SPEC_AT [0.2] HOLDC [1] HOLD_MAX [3] ENDW [1] END_MAX [8] MERGE_S [8] FALLBACK [1.4]
  TURN_MODEL [unset = LLM_MODEL]  (optional: a LoRA used for the turn question only)
  SPEAK_MODEL [unset = LLM_MODEL] TAGS [0]  (optional: a speaker-only LoRA that writes sound tags; with TAGS=1 the tags reach the talker, use prompts/system_en_tags.txt)
  VG [1] VGN [1]  (before the thought is done, a clause that opens with a bare verdict word, or states a number, is held like the conclusion)
  TURN_CHECKS [0.2,0.35,0.5,0.8,1.3,2.0] TURN_THRS [0.8,0.7,0.55,0.4,0.3,0.2] TURN_QLANG [auto]
  The packages on Hugging Face / ModelScope start this file with the settings in ../release.env, the ones the release is benchmarked with."""
import asyncio, aiohttp, base64, copy, hashlib, io, json, math, os, random, re, sys, time, uuid, wave
import numpy as np
from aiohttp import web
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core.turn import TurnConfig, TurnPolicy   # turn-taking state machine (v2/core/turn.py); parameters read from the same environment variables
from core import backchannel as BC   # the listener's sounds (BACKCHANNEL=1, or with BC_SESSION_OPT=1 per session: extra_body.engine.backchannel)
TCFG = TurnConfig.from_env()
E = os.environ.get
OAI_EVENTS = os.environ.get("OAI_EVENTS", "0") == "1"   # also send item ids + audio transcript events to sessions without session.type="realtime"
FADE_MS = float(E("FADE_MS", "20"))   # fade-in at the start of every synthesis: v2.0.3 often starts with a click (GPU retest of #36: clicks 0 -> 10 / 120)
LLM, LM, TTS, VOICE = E("LLM", "http://127.0.0.1:8001"), E("LLM_MODEL", "sophon-thinker"), E("TTS", "ws://127.0.0.1:8002/v1/audio/speech/stream"), E("VOICE", "chelsie")
BUILTIN_V = set(E("BUILTIN_VOICES", "chelsie,chelsie_en,chelsie_zh").split(","))   # brand_* come out garbled on the v2 talker (12-08 test)
TM = E("TURN_MODEL", "") or LM   # TURN_MODEL: a LoRA name used for the turn question only
SPK, TAGS = E("SPEAK_MODEL", "") or LM, E("TAGS", "0") == "1"   # SPEAK_MODEL: a LoRA name served by the same vLLM, used for the speaker requests only; TAGS=1: sound tags ([laughter], <strong>…) go to the talker as written
TH, BUD, LEAD, COWORK = float(E("TH", 2)), int(E("BUDGET", 1600)), float(E("LEAD", 1.2)), E("COWORK", "1") == "1"
HERE = os.path.dirname(os.path.abspath(__file__)); SYS_EN = open(E("SYSF", os.path.join(HERE, "prompts", "system_en.txt"))).read().strip(); SYS_ZH = E("SYS_ZH", "")
ABOUTF = E("ABOUTF", os.path.join(HERE, "prompts", "about.txt")); ABOUT = open(ABOUTF, encoding="utf-8").read().strip() if os.path.exists(ABOUTF) else ""
TSYS = [{"role": "system", "content": ABOUT}] if ABOUT else []
import contextvars; SPKV = contextvars.ContextVar("spk", default=None); SPEAK_PERSONA_BASE = E("SPEAK_PERSONA_BASE", "1") == "1"
BARE_DEFAULT = E("BARE_DEFAULT", "0") == "1"   # 1 = a session without instructions gets no identity text (no "You are Sophon" line, no about.txt for the thinker): who the model is comes from the weights
SYS_BARE = re.sub(r"^You are Sophon, a voice assistant that can hear, see and speak\.", "You can hear, see and speak.", SYS_EN)
THINK_PERSONA = E("THINK_PERSONA", "1") == "1"   # 12-09: the thinker gets the same character as the speaker (was: about.txt only, which says "a voice assistant")
ABOUT_REF = ("Reference facts about the model and the company. Use them only when the user asks about these things. They do not change who you are: "
             "if a character is described above, you stay that character in everything you think and say, and you say you are an AI only when the user seriously asks whether you are a real person.\n\n" + ABOUT) if ABOUT else ""
SXF = E("SPEAK_EXTRA", os.path.join(HERE, "prompts", "speaker_extra.txt")); SPEAK_X = open(SXF, encoding="utf-8").read().strip() if SXF != "0" and os.path.exists(SXF) else ""   # 12-09 (运维线, BK 批准): v1 conversation rules + identity facts appended to the SPEAKER's system prompt (before, only the thinker had the facts, so the speaker made up a CEO / a city and the thinker corrected it later)   # identity facts for the THINKER (the speaker has its own system prompt): without them the thinker reasons as the raw base model
FMINW = int(E("FIRST_MINW", "6"))   # 12-08 (运维线, BK 同意加快开头): the first clause of a reply also waits for FIRST_MINW words (Chinese: 2x characters) before it is cut, so the speech model gets more text up front
NOSETTLE1 = E("NOSETTLE1", "1") == "1"   # 12-08 (运维线): do not wait for the first clause's audio before asking for the second clause (the talker eats one text token per frame and starves at the start)
MINW = int(E("MINW", "6"))   # a clause ends at a boundary only once it has MINW words (fewer speaker calls -> fewer starved gaps in the voice); applies after the first clause of a reply, which still goes out as early as possible; 0 = off
SEG_MAX = int(E("SEG_MAX", "150"))   # rel7: close the running synthesis at the first clause end after this many characters; 0 = off
SEG_LEAD = float(E("SEG_LEAD", "0.8"))   # rel6: close the running synthesis when the next clause will only be written after more than LEAD + SEG_LEAD s of audio still to play; 0 = one synthesis per reply
QUIET = float(E("QUIET", "0.8"))  # rel5 (12-07): QUIET>0 closes the running synthesis before the silent wait (a starved speech model drops what comes after);   # >0: a filler is only spoken when the audio already sent is about to run out (wait for the thought in silence until then). Default OFF (12-07): a silent wait starves the speech model, which can then end the utterance and lose the final sentence (BBA 1,000: ~40% of replies lost their last sentence)
LOG = open(E("LOG", os.devnull), "a"); U = LLM + "/v1/chat/completions"; SR = 16000
CHECKS = [float(x) for x in E("TURN_CHECKS", "0.2,0.35,0.5,0.8,1.3,2.0").split(",")]; THRS = [float(x) for x in E("TURN_THRS", "0.8,0.7,0.55,0.4,0.3,0.2").split(",")]; QLANG = E("TURN_QLANG", "auto")   # QLANG: ask the turn question in this language whatever the session language (27B is more decisive with the Chinese wording)
HOLDC, HOLD_MAX = E("HOLDC", "1") == "1", float(E("HOLD_MAX", 3.0)); FILL = {"en": [" Let me", " Hold on, let me"], "zh": [" 让我", " 等一下，我"]}; CONC = re.compile(r"answer is|答案是", re.I); VG = E("VG", "1") == "1"; VGN = E("VGN", "1") == "1"; NUMW = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b|[一二三四五六七八九十两]个", re.I); VERD = re.compile(r"^\W*(yes|no|valid|invalid|true|false|是的|不是|对|不对)\b\W", re.I); ENDW, END_MAX = E("ENDW", "1") == "1", float(E("END_MAX", 8.0))
VG2 = E("VG2", "1") == "1"
if VG2: VERD = re.compile(VERD.pattern + r"|\b(is|are|was|were)\s+(not\s+)?(deductively\s+|logically\s+)?(valid|invalid)\b|\b(does|do)\s*(n.t|not)\s+(logically\s+)?follow\b|\bnot\s+valid\b|不成立|是成立", re.I)   # rel8: a validity verdict anywhere in a sentence is held while the thought is incomplete, not only at its start
GW_VERSION = "v2.1.0"   # set to the release tag when a runtime version is tagged (v2.0.1 shipped with the dev name by mistake)   # sophon-realtime v2 (unified engine); logged with every reply
FALLBACK = float(E("FALLBACK", 1.4)); MERGE_S = float(E("MERGE_S", 8.0)); SPEC_AT, SPEC_MIN = float(E("SPEC_AT", 0.2)), 0.3; SPEC_SHORT = float(E("SPEC_SHORT", 0.05))   # rel9: short turns (< LONG_S s of speech) are prepared after SPEC_SHORT s of silence (fast everyday replies); long turns after SPEC_AT s, so the end of a long question is not cut from what the model reasons about
# 12-09 (训练线, BK: v2 回到 v1 外壳灰度): the v1 duplex plugin's VAD constants and premature-reply merge rule; defaults = unchanged behaviour
VAD_MIN, VAD_K, ONSET_FR = float(E("VAD_MIN", "0.012")), float(E("VAD_K", "3.5")), int(E("ONSET_FR", "5"))
MERGE_T = float(E("MERGE_T", "2.0"))   # >0: v1 rule -- merge only if the user resumes within MERGE_T s after the turn was taken (instead of MERGE_S s of reply audio sent)
BARGE_MS = float(E("BARGE_MS", "450"))   # 12-09 (运维线, BK 批准): while a reply is playing, only BARGE_MS ms of the user's voice stop it; shorter sounds (noise, echo, "yeah") are ignored, so the reply is not cut and said again (launch night: 17% of replies were said twice after such cuts)
BC_Q = open(os.path.join(HERE, "prompts", "backchannel.txt"), encoding="utf-8").read().strip(); BC_GAIN = float(E("BC_GAIN", "0.75"))   # the listener's sounds are played a little quieter than a reply
BC_LOAD = BC.Load(int(E("BC_MAX_TALKING", "4")))   # more users talking at once than this: no sounds, turns are taken as with BACKCHANNEL=0 (0 = no limit)
LET = "ABCDEFGHIJ"
TURN_Q = {"zh": ("用户现在处于什么话轮状态？", ["话说完了，可以接话", "句子没说完，还在继续", "简短附和，不是要接话", "还在组织语言，或要求先等一下"]),
          "en": ("Has the user finished speaking?", ["finished, the assistant can reply", "not finished, still talking", "just a backchannel, not taking the turn", "hesitating or asking to wait"])}
TPL = {"en": ("Question: {q}", "Options:", "Answer with only the letter of the correct option.", "The user said: <|audio|>", 'The assistant had just said: "{c}"'),
       "zh": ("问题：{q}", "选项：", "请只回答正确选项的字母。", "用户说：<|audio|>", "助手刚才说的是：“{c}”")}
TQV3 = E("TURN_QV", "1") == "3"   # 6-option turn question (adds "only conditions so far" and "side talk / background"), the format the turn LoRAs are trained on; needed by SIDE_GATE
if TQV3: TURN_Q = {k: (v[0], list(v[1])) for k, v in json.load(open(os.path.join(HERE, "prompts", "turn_q.json"), encoding="utf-8"))["3"].items()}
FILL_HIST = E("FILL_HIST", "1") == "1"   # 0 = a filler the gateway started ("Let me…" / "让我…", written on by the speaker) is spoken but not kept in the conversation history (ops 12-15: fillers in the history were copied into later replies, "Let me guess, Let me guess…")
FILL_ONCE = E("FILL_ONCE", "0") == "1"   # 1 = a filler sentence already spoken in this session is not spoken again; the reply holds quietly for the thought instead
FNORM = lambda t: re.sub(r"[\W_]+", "", t.lower())
META_CUT = E("META_CUT", "0") == "1"   # (ops request 12-15) a filler ("Let me" / "让我") the speaker continues with talk about its own instructions is not spoken; the reply holds quietly instead
META_RE = re.compile(r"\b(the|my) (character|persona|role|instructions?|system prompt|reference facts|guidelines)\b|\bhow to (respond|reply|answer|introduce myself) naturally\b|\bthink about how (to|I)\b|怎么(自然|回答|回复|介绍自己)|(人设|设定|角色设定|提示词|系统提示|参考资料)", re.I)
SIDE_LIVE = E("SIDE_LIVE", "1") == "1"   # the early side-gate question shows what the reply has said so far (not the previous reply)
QLVL = open(os.path.join(HERE, "prompts", "level_question_en.txt")).read().replace("<|audio|>\n", "")
CUT = re.compile(r"[，。！？；!?;\n]|[,.](?=\s)");   # (marketing line's fix) never split inside 81.8 / 1,000 / Apache-2.0
CUT_ = 0; CL = "\n\nI have used up my reasoning budget, so I commit to the most likely answer now. The answer is:"
THINK_REL = E("THINK_REL", "0") == "1"
THINK_FIRST = E("THINK_FIRST", "0") == "1"   # baseline for the paper: the speaker starts only after the thought is complete (think first, then speak)
TTS_STREAM = E("TTS_STREAM", "1") == "1"   # ask the speech server to send audio progressively (first audio after ~0.05 s instead of after the whole sentence is synthesized)
# Character streaming (as in v1). The speech request is opened as soon as a clause has CS_OPEN words (Chinese: CS_OPEN + 1 characters); everything the
# speaker writes afterwards is appended to the SAME request through the mailbox the speech server reads every frame (plugin sophon_stream_tts;
# gateway and speech server must see the same SOPHON_TTS_MAILBOX directory). One reply = one synthesis; only a deliberate wait closes it.
MB = E("SOPHON_TTS_MAILBOX", "/dev/shm/sophon_tts"); CS_OPEN = int(E("CS_OPEN", "2")); LONG_HOLD, LONG_S = float(E("LONG_HOLD", "0")), float(E("LONG_S", "6")); BC_OFF_HOLD = float(E("BC_OFF_HOLD", "0.5")); WHOLE_G = E("WHOLE_G", "1") == "1"; os.makedirs(MB, exist_ok=True)

# ---- telephony audio: G.711 mu-law / A-law at 8 kHz (OpenAI Realtime "audio/pcmu" / "audio/pcma", legacy "g711_ulaw" / "g711_alaw") ----
_G711_DEC = {}
def _g711_table(codec):
    """256-entry decode table, the same values as the G.711 reference (audioop.ulaw2lin / alaw2lin)"""
    if codec not in _G711_DEC:
        b = np.arange(256, dtype=np.int32)
        if codec == "ulaw":
            u = ~b & 0xFF; ex, man = (u >> 4) & 7, u & 0x0F
            v = (((man << 3) + 0x84) << ex) - 0x84; v = np.where(u & 0x80, -v, v)
        else:
            a = b ^ 0x55; seg, t = (a & 0x70) >> 4, (a & 0x0F) << 4
            t = np.where(seg == 0, t + 8, (t + 0x108) << np.maximum(seg - 1, 0)); v = np.where(a & 0x80, t, -t)
        _G711_DEC[codec] = (v / 32768.0).astype(np.float32)
    return _G711_DEC[codec]
def g711_dec(b, codec):
    """G.711 bytes -> float32 in [-1, 1]"""
    return _g711_table(codec)[np.frombuffer(b, np.uint8)]
def g711_enc(x16, codec):
    """int16 array -> G.711 bytes (same codes as audioop.lin2ulaw / lin2alaw)"""
    x = x16.astype(np.int32)
    if codec == "ulaw":
        p = x >> 2; neg = p < 0; p = np.where(neg, -p, p); mask = np.where(neg, 0x7F, 0xFF)
        p = np.minimum(p, 8159) + 0x21
        seg = np.searchsorted(np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF]), p)
        out = np.where(seg >= 8, 0x7F, (np.minimum(seg, 7) << 4) | ((p >> (np.minimum(seg, 7) + 1)) & 0xF)) ^ mask
    else:
        p = x >> 3; neg = p < 0; mask = np.where(neg, 0x55, 0xD5); p = np.where(neg, -p - 1, p)
        seg = np.searchsorted(np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF]), p)
        man = np.where(seg < 2, p >> 1, p >> np.maximum(seg, 1)) & 0xF
        out = np.where(seg >= 8, 0x7F, (np.minimum(seg, 7) << 4) | man) ^ mask
    return (out & 0xFF).astype(np.uint8).tobytes()
def g711_codec(f):
    """a session audio format (string or {"type": ...}) -> "ulaw" / "alaw" / None"""
    if isinstance(f, dict): f = f.get("type")
    f = str(f or "").lower()
    return "ulaw" if f in ("audio/pcmu", "g711_ulaw", "pcmu") else "alaw" if f in ("audio/pcma", "g711_alaw", "pcma") else None

def fade_in(b, ms=None):
    """raised-cosine fade over the first FADE_MS of a pcm16 24 kHz chunk (no clip starts speaking that early, so no speech is lost)"""
    n = int(24000 * (FADE_MS if ms is None else ms) / 1000)
    x = np.frombuffer(b, "<i2").astype(np.float32); n = min(n, len(x))
    if n <= 0: return b
    x[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n)); return np.clip(x, -32768, 32767).astype("<i2").tobytes()
def mb_put(key, text, done, safe=0):
    p = os.path.join(MB, key)
    with open(p + ".tmp", "w", encoding="utf-8") as f: f.write(json.dumps({"text": text, "done": done, "safe": safe}, ensure_ascii=False))
    os.replace(p + ".tmp", p)
def mb_sweep():
    try:
        now = time.time()
        for f in os.listdir(MB):
            p = os.path.join(MB, f)
            if not f.startswith("_") and now - os.stat(p).st_mtime > 120: os.remove(p)
    except OSError: pass
CLEAN = lambda t: re.sub(r"[*#_`~]" if TAGS else r"[*#_`~>]", "", t).strip()
CJK = lambda ch: ord(ch) > 0x2E80
JOIN = lambda a, b: a + ("" if (not a or not b or CJK(a[-1]) or CJK(b[0])) else " ") + b
def cs_first(t, whole):
    """the opening words of an utterance that is still being written (None = not enough yet)"""
    if not t.strip(): return None
    if whole: return t
    if CJK(t[0]): return t[: CS_OPEN + 1] if len(t) >= CS_OPEN + 3 and not re.search(r"[A-Za-z0-9<\[]", t[: CS_OPEN + 3]) else None
    w = t.split(" ")
    if len(w) <= CS_OPEN or re.search(r"[<\[]", t): return None
    return " ".join(w[:CS_OPEN])
def guard_hit(t, tools=False):
    ms = [m for m in (CONC.search(t), VERD.search(t) if VG else None, NUMW.search(t) if VGN else None, TOOLNEG.search(t) if tools else None) if m]
    return min(m.start() for m in ms) if ms else None
FSPLIT = int(E("FIRST_SPLIT", "0"))   # 0 = off; N = the first sentence is sent to the speech model as its first N words (Chinese: N+2 characters), then the rest
def cutm(txt, lead, minw=None):
    minw = MINW if minw is None else minw
    if len(txt.strip()) < 2: return None
    pos = lead + 1
    while True:
        m = CUT.search(txt, pos)
        if m is None or minw <= 0: return m
        if len(txt[: m.end()].split()) >= minw or re.search(r"[\u4e00-\u9fff]", txt[: m.end()]) and len(txt[: m.end()].strip()) >= 2 * minw: return m
        pos = m.end()
def first_split(t, lang):
    if re.search(r"[\u4e00-\u9fff]", t):
        n = FSPLIT + 2; return [t[:n], t[n:]] if len(t) >= n + 5 and not re.search(r"[A-Za-z0-9<\[]", t[max(0, n - 3): n + 3]) else [t]
    w = t.split(" ")
    if len(w) < FSPLIT + 3 or re.search(r"[<\[\d]", " ".join(w[: FSPLIT + 1])): return [t]
    return [" ".join(w[:FSPLIT]), " ".join(w[FSPLIT:])]
def perm_of(qid, opts, seed=0):
    key = "\x1f".join([qid, "\x1e".join(opts), str(seed)]).encode(); rng = random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))
    p = list(range(len(opts))); rng.shuffle(p); return p
def turn_question(lang, said):
    q, opts = TURN_Q[lang]; tq, to, ti, head, sd = TPL[lang]; p = perm_of("turn", opts); s = " ".join((said or "").split())[-300:]
    a, b = head.split("<|audio|>")
    pre = (sd.format(c=s) + "\n\n" if s else "") + a; post = b + "\n\n" + "\n".join([tq.format(q=q), "", to] + [f"{LET[i]}. {opts[j]}" for i, j in enumerate(p)] + ["", ti]); return pre, post, p
def wav64(x):
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return base64.b64encode(bio.getvalue()).decode()
AU = lambda a: {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + a}}
def trim_sil(x, keep=0.3):
    """half duplex: drop leading / trailing silence of a committed buffer (keep 0.3 s)"""
    f = len(x) // 320
    if f == 0: return x[:0]
    e = np.sqrt((x[: f * 320].reshape(f, 320) ** 2).mean(1) + 1e-12); thr = max(0.01, 4.0 * float(np.percentile(e, 10))); v = np.where(e > thr)[0]
    if len(v) == 0: return x[:0]
    return x[max(0, v[0] * 320 - int(keep * SR)): min(len(x), (v[-1] + 1) * 320 + int(keep * SR))]
def dec_audio(b64, fmt="wav", rate=SR):
    """client audio (wav, or raw pcm16 / pcm_f32le at `rate`) -> 16 kHz mono float"""
    b = base64.b64decode(b64)
    if b[:4] == b"RIFF":
        with wave.open(io.BytesIO(b)) as w:
            ch, sw, rate = w.getnchannels(), w.getsampwidth(), w.getframerate(); raw = w.readframes(w.getnframes())
        if sw != 2: raise ValueError("wav must be 16-bit PCM")
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        if ch > 1: x = x[: len(x) // ch * ch].reshape(-1, ch).mean(1)
    elif fmt in ("pcm16", "pcm", "pcm_s16le"): x = np.frombuffer(b[: len(b) // 2 * 2], "<i2").astype(np.float32) / 32768
    elif fmt == "pcm_f32le": x = np.frombuffer(b[: len(b) // 4 * 4], "<f4").copy()
    else: raise ValueError("audio format %r is not supported: send wav (16-bit) or pcm16" % fmt)
    if rate != SR and len(x): x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)
    return x
async def post(s, body):
    for k in range(4):   # vLLM answers 500 "retryable" when its multimodal sender/receiver caches drift after aborted requests: just resend
        async with s.post(U, json=body) as r: j = await r.json()
        if "choices" in j: return j
        if (j.get("error") or {}).get("code") != 500: break
        await asyncio.sleep(0.02)
    raise RuntimeError(str(j)[:300])
def letters(j):
    top = {}
    for tk in j["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
        k = tk["token"].strip()
        if k not in top or tk["logprob"] > top[k]: top[k] = tk["logprob"]
    return top
def qlang_of(lang, said):   # 12-09: TURN_QLANG=auto -> ask the turn question in the conversation language (replay: 2s-fallback 15%->8.5% on English sessions)
    if QLANG and QLANG != "auto": return QLANG
    if said: return "zh" if CJKRE.search(said) else "en"
    return lang if lang in ("en", "zh") else "en"
async def turn_prob(s, a64, lang, said):
    pre, post_, perm = turn_question(qlang_of(lang, said), said)
    j = await post(s, dict(model=TM, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20, chat_template_kwargs={"enable_thinking": False},
                           messages=[{"role": "user", "content": ([{"type": "text", "text": pre}] if pre.strip() else []) + [AU(a64), {"type": "text", "text": post_}]}]))
    top = letters(j); z = np.array([top.get(LET[i], -1e9) for i in range(len(perm))]); z = np.exp(z - z.max()); z /= z.sum(); return float(z[perm.index(0)]), float(z[perm.index(2)]), (float(z[perm.index(5)]) if 5 in perm else 0.0)
async def judge(s, a64):
    j = await post(s, dict(model=LM, temperature=0, max_tokens=1, logprobs=True, top_logprobs=5, chat_template_kwargs={"enable_thinking": False}, messages=[{"role": "user", "content": UC(a64) + [{"type": "text", "text": QLVL}]}]))
    tl = letters(j); pa, pb = math.exp(tl.get("A", -30)), math.exp(tl.get("B", -30)); return pa / max(1e-9, pa + pb)
# The look gate (12-30): with a camera on, a reply that always carries the frame keeps talking about what it sees, asked or not. While the reply is prepared
# the thinker is asked, in one token, whether what the user said needs the picture; below the threshold the frame stays out of the reply.
LOOK_THR = float(E("LOOK_THR", "-1"))   # P(needs the picture) from which the frame goes with the reply; < 0 = off, every reply carries it (as before). Per session: extra_body.engine.look_thr
LOOK_WAIT = float(E("LOOK_WAIT", "0.6"))   # seconds; a later or failed answer counts as "needs it": a missed picture is worse than an extra one
LOOK_Q = "用户的摄像头开着。用户这句话要不要看画面？"   # asked in Chinese whatever the session language, as the turn question (TURN_QLANG=zh)
LOOK_O = ["要看摄像头画面或图片才能回答：问自己的样子、动作、表情、衣服、背景、手里或画面里的东西，让你看、认、数、读，或追问刚才看到的内容", "和画面没关系：打招呼、闲聊、问知识、问你自己、附和，或在回答你的问题", "听不清，或者不是在对你说话"]
async def look_prob(s, a64, said):
    """P(what the user said needs the camera picture). said: the reply before it, so that a follow-up ("and the other one?") is understood"""
    said = " ".join((said or "").split())[-200:]; pre = ("对话背景：你刚才说「%s」\n\n" % said if said else "") + "用户说："
    post_ = "\n\n问题：" + LOOK_Q + "\n\n选项：\n" + "\n".join("ABC"[i] + ". " + x for i, x in enumerate(LOOK_O)) + "\n\n只回答一个字母。"
    j = await post(s, dict(model=LM, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20, chat_template_kwargs={"enable_thinking": False}, messages=[{"role": "user", "content": [{"type": "text", "text": pre}, AU(a64), {"type": "text", "text": post_}]}]))
    t = letters(j); z = [math.exp(t.get(x, -30)) for x in "ABC"]; return z[0] / max(1e-9, sum(z))
class A64(str):
    """the user's audio (base64 wav) for one reply, plus the camera / picture frame that goes with it (vision, 12-08)"""
    img = None
VIS_TTL = float(E("VIS_TTL", "10"))   # a frame is shown to the model for this many seconds after it arrived
def UC(a64):
    """a user turn -> message content: base64 wav (A64, maybe with a camera frame), or {"text", "audio", "img"} (typed text / chat API)"""
    if isinstance(a64, dict):
        img = a64.get("img"); base = ([AU(a64["audio"])] if a64.get("audio") else []) + ([{"type": "text", "text": a64["text"]}] if a64.get("text") else [])
    else:
        img = getattr(a64, "img", None); base = [AU(a64)] if a64 else []
    return ([{"type": "image_url", "image_url": {"url": img}}] if img else []) + base
SGLANG_TYPES = {"sglang.say": "session.say", "sglang.note": "session.note", "sglang.input_image.append": "input_image_buffer.append"}
def sglang_event(e):
    """An SGLang-Omni /v1/realtime client event in this engine's own form: sglang.say / sglang.note / sglang.input_image.append;
    session.sglang.engine / .voice (= extra_body.engine / .voice; extra_body wins); a function_call_output item's sglang.say / sglang.speak
    (= tool_result say / speak). session.sglang.engine.silent_tools: after a call of these tools nothing more is said (as speak=false).
    Other events are returned as they are."""
    ty = e.get("type")
    if ty in SGLANG_TYPES: return dict(e, type=SGLANG_TYPES[ty])
    if ty == "session.update" and isinstance((e.get("session") or {}).get("sglang"), dict):
        x = dict(e["session"]); sg = x.pop("sglang"); eb = dict(x.get("extra_body") or {})
        for k in ("engine", "voice"):
            if k in sg and k not in eb: eb[k] = sg[k]
        x["extra_body"] = eb; return dict(e, session=x)
    if ty == "conversation.item.create" and isinstance((e.get("item") or {}).get("sglang"), dict):
        it = dict(e["item"]); sg = it.pop("sglang")
        if sg.get("say"): it["say"] = sg["say"]
        if sg.get("speak") is False: it["speak"] = False
        return dict(e, item=it)
    return e
def img_url(b):
    b = (b or "").strip()
    return b if b.startswith("data:image/") else ("data:image/jpeg;base64," + b) if b else None
HIST_IMG = E("HIST_IMG", "0") == "1"   # 12-09 hotfix: past turns do not re-send their camera frame (vLLM limit: 2 images per prompt)
TC_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S); FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S); PA_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)
def fit_args(call, tools):
    """Tool-call arguments follow the declared JSON schema types: the model writes <parameter=zip>19122</parameter>, which parses as a number,
    but a "string" parameter must get "19122" (a number never matches a stored zip code, and "01234" would lose its leading zero)."""
    fn = next((t.get("function") or {} for t in tools or [] if (t.get("function") or {}).get("name") == call.get("name")), None)
    props = ((fn or {}).get("parameters") or {}).get("properties") or {}
    def fit(v, sc):
        ty = (sc or {}).get("type")
        if ty == "string" and isinstance(v, (int, float)) and not isinstance(v, bool): return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        if ty == "boolean" and isinstance(v, str) and v.strip().lower() in ("true", "false"): return v.strip().lower() == "true"
        if ty == "array" and isinstance(v, list): return [fit(x, (sc or {}).get("items")) for x in v]
        return v
    if isinstance(call.get("arguments"), dict) and props: call["arguments"] = {k: fit(v, props.get(k)) for k, v in call["arguments"].items()}
    return call
def parse_calls(txt):
    out = []
    for blk in TC_RE.findall(txt):
        m = FN_RE.search(blk)
        if m:
            args = {}
            for k, v in PA_RE.findall(m.group(2)):
                v = v.strip()
                try: args[k] = json.loads(v)
                except Exception: args[k] = v
            out.append({"name": m.group(1).strip(), "arguments": args}); continue
        try: j = json.loads(blk.strip()); out.append({"name": j["name"], "arguments": j.get("arguments") or {}})
        except Exception: pass
    return out
TOOL_ROUNDS, TOOL_WAIT, TBUD, TWAIT = int(E("TOOL_ROUNDS", "4")), float(E("TOOL_WAIT", "90")), int(E("TOOL_BUDGET", "1200")), float(E("TWAIT", "90"))
# 12-10 (运维线): TOOLS_ASYNC=1 -- a call to a DIRECT tool (delegate) is handed off and the thought ends there; the engine keeps no waiting state.
# The result comes back as a session event at any time (before, during or after the reply, or after the user spoke again) and is said then.
# Before: the thought awaited the result inside its coroutine, so when the user spoke and the thought was cancelled, a result arriving later was dropped.
TOOLS_ASYNC = E("TOOLS_ASYNC", "0") == "1"
def drop_used_calls(reuse, st, completed=False):
    """A call is reused only by the reply that replaces a cut one. Its answer is spent once the reply that has it was said to the end (completed=True),
    or once another reply makes a different call (the world has moved on: "close the hatch", "open it", "close the hatch" is three actions)."""
    for k, v in list(reuse.items()):
        if v[1].done() and (v[0] in {c["call_id"] for c in st["calls"]} if completed else v[3] is not st): del reuse[k]
CALL_REUSE_S = float(E("CALL_REUSE_S", "30"))   # a call (same tool, same arguments) still waiting from a reply the user cut is reused by the next reply
DIRECT_TOOLS = set(x.strip() for x in E("DIRECT_TOOLS", "delegate").split(",") if x.strip())
# 12-18 (SGLive): engine options per session, so one deployment serves clients that need different turn-taking / tool settings.
# session.update {session: {extra_body: {engine: {...}}}}; a key that is not given keeps the process setting (the env var), out-of-range values are clamped.
OPT_NUM = {"long_hold": (0.0, 2.0), "twait": (0.3, 90.0), "fallback": (0.5, 4.0), "vad_k": (1.5, 8.0), "look_thr": (-1.0, 1.0)}
OPT_BOOL = ("fill_once", "fill_hist", "meta_cut", "dedupe", "backchannel", "tool_first", "tool_quick")
BC_SESSION_OPT = E("BC_SESSION_OPT", "0") == "1"   # 1 = a session may set "backchannel" itself; 0 = BACKCHANNEL decides, and a session may only turn the sounds off
def engine_opts(eo, old=None):
    """eo: the client's extra_body.engine dict. Returns the session's option dict (old updated); unknown keys and bad values are ignored."""
    out = dict(old or {})
    if not isinstance(eo, dict): return out
    for k, (lo, hi) in OPT_NUM.items():
        v = eo.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v: out[k] = min(hi, max(lo, float(v)))
    for k in OPT_BOOL:
        if isinstance(eo.get(k), bool) and (k != "backchannel" or BC_SESSION_OPT or eo[k] is False): out[k] = eo[k]
    for k in ("direct_tools", "silent_tools"):   # silent_tools (12-19, SGLang-Omni form): nothing more is said after their call (as tool_result speak=false)
        dt_ = eo.get(k)
        if isinstance(dt_, list): out[k] = set(str(x).strip() for x in dt_[:16] if isinstance(x, str) and x.strip())
    return out
# 12-18 (SGLive): plain chat straight to the thinker (text out; no thought budget, no speaker, no audio): one model call per agent step,
# e.g. an executor that reads a screenshot and writes its actions. Asked for by model name (RAW_MODELS) or "raw": true.
RAW_MODELS = set(x.strip() for x in E("RAW_MODELS", "sophon-v2-executor").split(",") if x.strip())
RAW_KEYS = ("messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop", "stream", "stream_options", "seed", "response_format", "presence_penalty", "frequency_penalty")
RAW_MAX = int(E("RAW_MAX_TOKENS", "2048"))
def raw_body(body, lm):
    """the request sent to the thinker for a raw chat, or None when it is not a raw chat / has no messages."""
    if not (body.get("raw") is True or (body.get("extra_body") or {}).get("raw") is True or (body.get("model") or "") in RAW_MODELS): return None
    if not isinstance(body.get("messages"), list) or not body["messages"]: return None
    f = {k: body[k] for k in RAW_KEYS if k in body}; f["model"] = lm
    mt = f.pop("max_completion_tokens", None) or f.get("max_tokens") or 1024
    f["max_tokens"] = max(1, min(int(mt), RAW_MAX))
    ck = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    f["chat_template_kwargs"] = {"enable_thinking": bool(ck.get("enable_thinking", False))}
    return f
LSTRIP = re.compile(r"^[\s。，、,.!！?？;；:：…]+")
TQUIET = float(E("TQUIET", "0.3"))   # tool mode: no tool call by the time the opening clause has played + TQUIET s -> go on speaking (-1: always wait for the thought, as v2gw_t5)
PROG_SAY_S = float(E("PROG_SAY_S", "8")); SAY_TAIL = float(E("SAY_TAIL", "1.2")); PAD_MAX = float(E("PAD_MAX", "0"))   # unified engine: default 0 = v2gw-1.0.1 behaviour; v2h deployments set PAD_MAX=0.8   # tool mode: after this many seconds of silence while waiting for a result, say one short "still working" line (0 = never)
TOOL_FIRST = E("TOOL_FIRST", "0") == "1"   # 1 = with tools declared nothing is said until the thinker has decided; a call is announced with one fixed line (TFILL) and the answer goes on from the result (the packages up to v2.0.3 worked this way). 0 = the speaker opens the reply while the thinker decides. A session chooses with extra_body.engine.tool_first; one that sets silent_tools (SGLive: the model words its own "On it") gets 0 unless it asks
# TOOL_QUICK=1 (used where TOOL_FIRST is): the model does not wait for the whole thought, it first sorts the request with one letter (about 0.1 s, asked of the thinker
# while the turn is being decided): A = can be answered right away, B = one of the declared tools does it, C = nothing here can do it. A starts at once; for B and C the
# speaker is given its first words (TOOL_START) and what the tools are, and starts at once too. No clear letter: the reply waits for the thought, as without it.
TOOL_QUICK = E("TOOL_QUICK", "0") == "1"
TOOL_Q = open(os.path.join(HERE, "prompts", "tool_quick.txt"), encoding="utf-8").read().strip()
TOOL_START = {"zh": {"B": "我帮你", "C": "我没法"}, "en": {"B": "Let me", "C": "I can't"}}
TOOL_NOTE = {"zh": ("【工具】后台会替你调用下面这些工具：\n%s\n用户要的事能用其中某个工具办时：只用一句很短的话说你正在查或正在办（说出具体查什么），不要说你查不了，也不要猜结果；结果出现在你的思考里以后再说。"
                    "\n上面没有工具能办的事：直接说你现在做不到，绝不能假装正在做或已经做了，也不要编内容。\n其他聊天和常识问题照常直接回答，不要提工具。"),
             "en": ("[Tools] These tools are called for you in the background:\n%s\nIf one of them can do what the user asks: say in one very short sentence what you are checking or doing. Do not say that you cannot, and do not guess the result; tell it once it is in your thoughts."
                    "\nIf none of them can do it: say plainly that you can't do that. Never pretend that you are doing it or have done it, and never make up content.\nAnswer all other talk and general knowledge directly, without mentioning tools.")}
TOOL_NONE = {"zh": "用户这次要的事，你没有任何工具能办到。第一句就用自己的话老实说这件事你现在做不到，再给一个他自己能用的办法。不能说正在做、马上做或已经做了，也不能答应帮他做别的你没有工具能做的事。",
             "en": "No tool of yours can do what the user asks this time. In the first sentence say in your own words that you can't do it, then give one way they can do it themselves. Never say that you are doing it, will do it or have done it, and offer nothing that no tool of yours can do."}
TOOL_TELL = {"zh": "工具的结果已经在你的思考里，用户还没有听到。现在用一两句话把结果告诉他，不要重复刚才那句开场。",
             "en": "The tool's result is in your thoughts now and the user has not heard it. Tell it in one or two sentences; do not repeat your opening line."}
SILENT_END = "\nConclusion: this was handled in the background and needs no words; say nothing more."
# The result is in and the speaker still has nothing to add after TOOL_TELL (an earlier turn ended on the same opening line, and it copies that turn): it is asked for it, as the last message
TOOL_ASK = {"zh": "（系统提示，不是用户说的）工具的结果出来了，用户还在等。现在直接把结果告诉用户，一两句话。",
            "en": "(A note from the system, not from the user.) The tool's result is in and the user is still waiting for it. Tell them the result now, in one or two sentences."}
# TOOL_LATE=1: the user spoke over a reply that was waiting for a tool and asked for something else. The first call's result is told when it comes, between the other replies.
TOOL_LATE = E("TOOL_LATE", "0") == "1"
TOOL_LATE_Q = {"zh": "（系统提示，不是用户说的）刚才被打断的那件事有结果了。\n调用：%s\n结果：%s\n如果用户后来说了不用、取消，或者改了要求，或者上面其实还没有结果，只回答 NO。否则用一两句口语把结果告诉用户，开头点明是哪件事，保留数字和名字。",
               "en": "(A note from the system, not from the user.) The result of the request that was interrupted has come in.\nCall: %s\nResult: %s\nIf the user has since cancelled that request or changed it, or there is no result in it yet, answer only NO. Otherwise tell the user the result in one or two spoken sentences, in the language of the conversation; say first what it is about, and keep numbers and names."}
def tool_lines(tools): return "\n".join("- %s: %s" % (f.get("name"), (f.get("description") or "").strip().split("\n")[0][:160]) for f in ((x.get("function") or {}) for x in tools or []))
async def tool_letter(s, hist, a64, tools, sysp=""):
    """A / B / C, or "?" when the model gives no clear letter. Asked the way DuplexJev is trained to answer: the audio, then a question with lettered options; the conversation so far is one line of text"""
    head, q = TOOL_Q.split("\n===\n")
    head = head.replace("{tools}", tool_lines(tools)).replace("{instructions}", (sysp or "").strip()[:6000] or "(none)")
    ago = " / ".join(("user: %s; " % h["user"]["text"][:120] if isinstance(h.get("user"), dict) and h["user"].get("text") else "") + "assistant: " + " ".join((h.get("text") or "").split())[-200:] for h in hist[-2:])
    j = await post(s, dict(model=LM, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20, chat_template_kwargs={"enable_thinking": False}, messages=[{"role": "system", "content": head},
                           {"role": "user", "content": ([{"type": "text", "text": "The conversation just before: %s\n\n" % ago}] if ago else []) + [{"type": "text", "text": "The user said: "}] + UC(a64) + [{"type": "text", "text": "\n\n" + q}]}]))
    top = letters(j); p = {c: math.exp(top.get(c, -99)) for c in "ABC"}; c = max(p, key=p.get)
    return c if p[c] > 0.4 else "?"
TFILL = {"en": E("TOOL_FILL_EN", "Let me check."), "zh": E("TOOL_FILL_ZH", "我查一下。")}   # "" = no line
PROG_SAY = {"zh": E("PROG_SAY_ZH", "稍等一下，我这边还在处理。"), "en": E("PROG_SAY_EN", "Just a moment, I'm still on it.")}
TGUIDE = {"zh": ("\n\n【本次运行方式】开场的那句过渡语（“好嘞”“我查一下”之类）由语音模块替你说，你不用写、也不用考虑要不要先说。"
                 "你只需判断：用户要的事需要后端或设备（查实时信息、控制设备、调用功能）就立刻调用工具，参数用用户原话；闲聊、常识直接回答。不要反复斟酌规则。"),
          "en": ("\n\n[How this runs] The short spoken lead-in (\"Sure\", \"Let me check\") is said for you by the voice module; do not write it or weigh whether to say it first. "
                 "Only decide: if the request needs the backend or a device (live information, device control, a function), call the tool right away with the user's own words; "
                 "answer chit-chat and general knowledge yourself. Do not deliberate over the rules.")}   # v2h-0.1.1: the persona's "say a lead-in first" vs "do not say the prompts yourself" made the thinker deliberate 3–6 s before device calls (48-request probe: median 2.0 -> 1.2 s, max 6.1 -> 2.15 s)
def tool_mark(t, tools):
    """Where the speaker started writing a tool call in t, or None (tool sessions only). The speaker sees "[called name(args) -> result]"
    in the thought and sometimes copies it, as markup (<tool_call>, <function=...>, <parameter ...>), as plain text ("answer_confirmation(approve=True)",
    sometimes split over two clauses) or as the bracket itself. With character streaming the clause reaches the talker while it is written, so this is
    checked as a guard inside clause() and the markup never reaches the talker (it was read aloud as several seconds of noise, with no text logged).
    A tool name counts only as a call ("name(") -- tools are often named with ordinary words ("search", "type") -- or, for the first half of a
    split call, on its own when it cannot be an ordinary word (it has "_" or "." or a lower-to-upper case change, like "answer_confirmation")."""
    if not tools: return None
    hits = [m.start() for m in (TOOL_MARKUP.search(t), TOOL_ARGS.search(t), TOOL_CALLED.search(t)) if m]
    for x in tools:
        n = (x.get("name") or (x.get("function") or {}).get("name")) if isinstance(x, dict) else None
        if not n: continue
        m = re.search(r"(?<![\w.])" + re.escape(n) + r"\s*\(", t)
        if m is None and TOOL_NAMEISH.search(n): m = re.search(r"(?<![\w.])" + re.escape(n) + r"(?![\w.])", t)
        if m: hits.append(m.start())
    return min(hits) if hits else None
TOOL_NAMEISH = re.compile(r"[_.]|[a-z][A-Z]")   # a tool name that cannot be an ordinary word
TOOL_MARKUP = re.compile(r"<\s*/?\s*(tool_call|function\b|function=|parameter)")
TOOL_ARGS = re.compile(r"^\s*\(\s*\w+\s*=")   # the second half of a call split over two clauses: "(approve=True)"
TOOL_CALLED = re.compile(r"\[\s*called\b")
TOOLNEG = re.compile(r"(已经?|都)(帮你|帮您|为您|给你|给您|为你)?(关|开|打开|关闭|关掉|调|设置|设好|切换|播放|发送|发出|完成|办好|搞定|订好|预约)|(关|开|调|设置|办|弄|搞)好了|搞定了|\b(done|turned (on|off)|switched (on|off)|all set)\b|没有实时|无法(获取|查|联网|访问)|查不到|没法查|不能查|没有联网|不知道(现在|今天|明天)|(don.t|do not|cannot|can.t) (have|access|check|get|look)|no (real.time|live) (data|information|access)|real-time (data|information|access)", re.I)
def hist_msgs(hist, tools=True):
    """tools=False (the speaker): the tool calls / results of earlier turns are left out, or the speaker copies the raw call markup into speech"""
    m = []
    for h in hist[-4:]: m += [{"role": "user", "content": [p for p in UC(h["user"]) if HIST_IMG or p.get("type") != "image_url"]}] + ((h.get("tool_msgs") or []) if tools else []) + [{"role": "assistant", "content": h["text"]}]
    return m
async def thinker(s, hist, a64, st):
    if st.get("tools"): return await thinker_tools(s, hist, a64, st)
    for k in range(4):
        await thinker1(s, hist, a64, st)
        if not (st.get("err") and "500" in st["err"] and st["ntok"] == 0 and k < 3): break
        st.pop("err", None); st["done"] = False; await asyncio.sleep(0.02)
_TS = [0]
async def thinker1(s, hist, a64, st):
    body = dict(model=LM, temperature=0, max_tokens=BUD, stream=True, chat_template_kwargs={"enable_thinking": True}, messages=st.get("tsys", TSYS) + hist_msgs(hist) + [{"role": "user", "content": UC(a64)}]); txt = ""
    try:
        async with s.post(U, json=body) as resp:
            async for line in resp.content:
                x = line.decode().strip()
                if x.startswith("{") and '"error"' in x: raise RuntimeError(x[:200])
                if not x.startswith("data:") or x[5:].strip() == "[DONE]": continue
                jj = json.loads(x[5:])
                if "error" in jj: raise RuntimeError(str(jj)[:200])
                for c in jj.get("choices", []):
                    d = c.get("delta") or {}; piece = d.get("reasoning_content") or d.get("reasoning") or d.get("content") or ""
                    if not piece or st["closed"]: continue
                    txt += piece; st["ntok"] += 1
                    if st.get("emit") and "</think>" not in txt and piece.replace("<think>", ""): await st["emit"](dict(type="thought.delta", sid=st.get("sid"), delta=piece.replace("<think>", "")))   # standby 12-08: thinking stream for the Spaces
                    if "</think>" in txt: st["closed"] = True; st["text"] = txt.split("</think>")[0].replace("<think>", "").strip()
                    else: st["text"] = txt.replace("<think>", "").strip()
        if not st["closed"]:
            j = await post(s, dict(model=LM, temperature=0, max_tokens=24, stop=["\n", "</think>"], add_generation_prompt=False, chat_template_kwargs={"enable_thinking": True, "prefill_think": True},
                                   messages=st.get("tsys", TSYS) + hist_msgs(hist) + [{"role": "user", "content": UC(a64)}, {"role": "assistant", "reasoning": st["text"] + CL, "content": ""}]))
            m = j["choices"][0]["message"]; c = (m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip() or "unknown"; st["text"] += CL + " " + c; st["cut"] = True
    except asyncio.CancelledError: raise
    except Exception as e: st["err"] = repr(e)[:200]
    st["done"] = True; st["t_done"] = time.monotonic()
    if st.get("emit"):
        try: await st["emit"](dict(type="thought.done", sid=st.get("sid")))
        except Exception: pass
def call_xml(name, args):
    """a call in the thinker's own format (for calls that come back in chat history)"""
    if isinstance(args, str):
        try: args = json.loads(args or "{}")
        except Exception: args = {}
    ps = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in (args or {}).items())
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (name, ps)
def norm_tools(tl):
    out = []
    for t in tl or []:
        if not isinstance(t, dict): continue
        if "function" in t: out.append({"type": "function", "function": t["function"]})
        elif t.get("name"): out.append({"type": "function", "function": {k: v for k, v in t.items() if k != "type"}})
    return out
async def thinker_tools(s, hist, a64, st):
    """tool mode (from v2gw_t5): think with the session instructions + tools; a tool call goes to the client, its final result comes back as a tool message.
    DIRECT_TOOLS: the result is the answer itself -> the thought is complete at once (the speaker says it). Other tools: think again with the result (at most TOOL_ROUNDS)."""
    sp = (st.get("sysp") or "") + TGUIDE.get(st.get("lang") or "zh", TGUIDE["en"])
    carry = list(st.get("carry") or [])   # (chat completions) calls already made for this user turn and their results
    msgs = ([{"role": "system", "content": sp}] if sp.strip() else []) + hist_msgs(hist) + [{"role": "user", "content": UC(a64)}] + carry
    if carry: st["tool_msgs"] = list(carry)
    try:
        for rnd in range(TOOL_ROUNDS):
            body = dict(model=LM, temperature=0, max_tokens=TBUD, stream=True, tools=st["tools"], tool_choice="none", chat_template_kwargs={"enable_thinking": True}, messages=msgs)
            reas = ""; cont = ""
            async with s.post(U, json=body) as resp:
                async for line in resp.content:
                    x = line.decode().strip()
                    if x.startswith("{") and '"error"' in x: raise RuntimeError(x[:300])
                    if not x.startswith("data:") or x[5:].strip() == "[DONE]": continue
                    jj = json.loads(x[5:])
                    if "error" in jj: raise RuntimeError(str(jj)[:300])
                    for c in jj.get("choices", []):
                        d = c.get("delta") or {}; r_ = d.get("reasoning_content") or d.get("reasoning") or ""; c_ = d.get("content") or ""
                        if r_: reas += r_
                        if c_: cont += c_
                        if r_ or c_:
                            st["ntok"] += 1
                            if "</think>" not in cont and not reas: st["text"] = (st["base"] + cont.replace("<think>", "")).strip()
                            elif r_: st["text"] = (st["base"] + reas).strip()
            if not reas and "</think>" in cont: reas, cont = cont.split("</think>", 1); reas = reas.replace("<think>", "")
            elif not reas and "<tool_call>" not in cont: reas, cont = cont.replace("<think>", ""), ""
            calls = [fit_args(c_, st.get("tools")) for c_ in parse_calls(cont)]
            if not calls:
                st["text"] = (st["base"] + reas).strip() + (("\nConclusion: " + cont.strip()) if cont.strip() else ""); break
            if st.get("return_calls"): st["calls_out"] = calls; st["reas_out"] = reas; break   # chat completions: the calls go back to the caller
            tmsgs = [{"role": "assistant", "reasoning": reas, "content": cont}]; direct = False; handed = 0
            for cl in calls[:2]:
                if st.get("released") is not None: await st["released"].wait()   # never act on a turn that has not been released
                known = {(t.get("function") or {}).get("name") for t in st.get("tools") or []}
                if known and cl["name"] not in known:   # never hand the client a call to a tool it did not declare (policies name tools the CALLER runs on their own device)
                    out = "error: %s is not one of your tools. If it is something the caller does on their own phone or computer, tell them exactly what to do and ask what they see." % cl["name"]
                    tmsgs.append({"role": "tool", "tool_call_id": "local_" + os.urandom(4).hex(), "content": out})
                    st["base"] += f"{reas.strip()}\n[{cl['name']} -> {out}]\n"; reas = ""
                    LOG.write(json.dumps(dict(ev="tool_call_undeclared", name=cl["name"], args=cl["arguments"]), ensure_ascii=False) + "\n"); LOG.flush()
                    continue
                # the same call from a reply that was cut (the user went on talking) is still waiting for its result: reuse it, do not call twice
                key = cl["name"] + json.dumps(cl["arguments"], sort_keys=True, ensure_ascii=False); prev = st["reuse"].get(key); reused = False
                if prev is not None and (prev[1].done() or prev[0] in st["pending"]) and time.monotonic() - prev[2] < CALL_REUSE_S:   # still waiting, or answered after the cut
                    cid, fut = prev[0], prev[1]; reused = True; st.get("taken", set()).add(cid)
                else:
                    drop_used_calls(st["reuse"], st)
                    cid = "call_" + os.urandom(6).hex(); fut = asyncio.get_running_loop().create_future()
                    if not (TOOLS_ASYNC and cl["name"] in st.get("direct_tools", DIRECT_TOOLS)): st["pending"][cid] = fut; st["reuse"][key] = (cid, fut, time.monotonic(), st)
                    else: st["open_calls"][cid] = dict(cl, t=time.monotonic())
                if st.get("announce") is not None and not st["announce"].is_set():   # TOOL_FIRST: the line is said, and its response open, before the call goes out in it
                    st["calling"] = True
                    try: await asyncio.wait_for(st["announce"].wait(), 5)
                    except asyncio.TimeoutError: st["announce"].set()
                st["calls"].append(dict(call_id=cid, **cl))
                if not reused:
                    if st.get("emit_std"):   # OpenAI Realtime clients (LiveKit, Pipecat, the openai SDK) read the call from these events
                        args_ = json.dumps(cl["arguments"], ensure_ascii=False); item = {"id": "item_" + cid[5:], "type": "function_call", "status": "completed", "call_id": cid, "name": cl["name"], "arguments": args_}
                        await st["emit"](dict(type="response.output_item.added", response_id=st.get("rid"), output_index=0, item=dict(item, status="in_progress")))
                        await st["emit"](dict(type="response.function_call_arguments.done", response_id=st.get("rid"), item_id=item["id"], output_index=0, call_id=cid, name=cl["name"], arguments=args_))
                        await st["emit"](dict(type="response.output_item.done", response_id=st.get("rid"), output_index=0, item=item))
                    await st["emit"](dict(type="tool_call", call_id=cid, name=cl["name"], arguments=cl["arguments"]))
                LOG.write(json.dumps(dict(ev="tool_call", call_id=cid, name=cl["name"], args=cl["arguments"], handed=cid in st["open_calls"], reused=reused), ensure_ascii=False) + "\n"); LOG.flush()
                if cid in st["open_calls"]:   # handed off: no waiting here; the result is a later session event
                    st["base"] += f"{reas.strip()}\n[called {cl['name']}({json.dumps(cl['arguments'], ensure_ascii=False)}) -> handed off; the result is not here yet and will be told to the user when it arrives]\n"; reas = ""; handed += 1
                    continue
                st.get("owner", {})[cid] = st
                try: out = await asyncio.wait_for(asyncio.shield(fut), TOOL_WAIT)   # shield: a cut reply leaves the call open for the reply that replaces it
                except asyncio.TimeoutError: out = "后端暂时没有结果，请告诉用户稍后再试。" if (st.get("lang") or "zh") == "zh" else "error: the tool did not answer in time"; st["pending"].pop(cid, None)
                else: st["pending"].pop(cid, None)
                tmsgs.append({"role": "tool", "tool_call_id": cid, "content": str(out)})
                st["base"] += f"{reas.strip()}\n[called {cl['name']}({json.dumps(cl['arguments'], ensure_ascii=False)}) -> {str(out)[:1500]}]\n"; reas = ""
                if cl["name"] in st.get("direct_tools", DIRECT_TOOLS): direct = True
                if cl["name"] in st.get("direct_tools", DIRECT_TOOLS) and cid in st.get("says", {}): st["say_direct"] = st["says"].pop(cid)
                if cid in st.get("silent", ()) or cl["name"] in st.get("silent_tools", ()): st["silent"].discard(cid); direct = "silent"
            if handed and handed == len(calls[:2]): st["text"] = st["base"].strip(); break
            st["text"] = st["base"].strip(); msgs += tmsgs; st["tool_msgs"] += tmsgs
            if direct == "silent":
                st["text"] += SILENT_END; break
            if direct:
                st["direct"] = True; st["text"] += "\nConclusion: tell the user what the result above says, in the session's language, keeping its facts, numbers and names."; break
    except asyncio.CancelledError: raise
    except Exception as e: st["err"] = repr(e)[:300]
    st["done"] = True; st["closed"] = True; st["t_done"] = time.monotonic()
def tb(st, lvl):
    if lvl == 0: return "[think-level: 0]"
    t = st["text"]; return "[think-level: 1]" + ("\n" + t + ("" if (st["done"] or st["closed"]) else " …") if t else "")
async def speak(s, sysp, hist, a64, reasoning, said, max_new, clause):
    for k in range(4):
        try: return await speak1(s, sysp, hist, a64, reasoning, said, max_new, clause)
        except RuntimeError as e:
            if "500" not in str(e) or k == 3: raise
            await asyncio.sleep(0.02)
async def speak1(s, sysp, hist, a64, reasoning, said, max_new, clause):
    msgs = ([{"role": "system", "content": sysp}] if sysp else []) + hist_msgs(hist, False) + [{"role": "user", "content": UC(a64)}, {"role": "assistant", "reasoning": reasoning, "content": said}]
    body = dict(model=(SPKV.get() or SPK), messages=msgs, temperature=0, max_tokens=max_new, stream=True, add_generation_prompt=False, chat_template_kwargs={"enable_thinking": False, "prefill_last": True}); txt = ""; eos = False
    async with s.post(U, json=body) as resp:
        async for line in resp.content:
            x = line.decode().strip()
            if x.startswith("{") and '"error"' in x: raise RuntimeError(x[:200])
            if not x.startswith("data:") or x[5:].strip() == "[DONE]": continue
            j = json.loads(x[5:])
            if "choices" not in j: raise RuntimeError(str(j)[:200])
            for c in j["choices"]:
                txt += (c.get("delta") or {}).get("content") or ""
                if c.get("finish_reason") == "stop": eos = True
            if clause and len(txt.strip()) >= 2 and CUT.search(txt, len(txt) - len(txt.lstrip()) + 1): break
    if clause:
        lead = len(txt) - len(txt.lstrip()); m = CUT.search(txt, lead + 1) if len(txt.strip()) >= 2 else None
        if m:
            if m.end() < len(txt): eos = False
            txt = txt[: m.end()]
    return txt, eos
async def listener_letter(s, a64, extra):
    """what a listener does at this pause, as the model writes it (BC_Q): yields the text so far"""
    body = dict(model=LM, temperature=0, max_tokens=8, stream=True, chat_template_kwargs={"enable_thinking": False}, messages=[{"role": "system", "content": BC_Q + extra}, {"role": "user", "content": [AU(a64)]}]); txt = ""
    async with s.post(U, json=body) as resp:
        async for line in resp.content:
            x = line.decode().strip()
            if x.startswith("{") and '"error"' in x: raise RuntimeError(x[:200])
            if not x.startswith("data:") or x[5:].strip() == "[DONE]": continue
            j = json.loads(x[5:])
            if "choices" not in j: raise RuntimeError(str(j)[:200])
            for c in j["choices"]: txt += (c.get("delta") or {}).get("content") or ""
            if txt.strip(): yield txt.strip()
class Sess:
    def __init__(self, ws, app):
        self.ws, self.s = ws, app["s"]; self.lang = "en"; self.sysp = None; self.tsysp = None; self.hist = []; self.last_said = ""; self.fills_used = set()
        self.tp = TurnPolicy(TCFG); self.check_task = None; self.nresp = 0; self.opts = {}   # opts: per-session engine options (engine_opts)
        self.sounds = BC.Sounds(); self.bc_task = None
        self.manual = False; self.mbuf = []; self.parts = []   # half duplex: audio since the last commit; committed / typed user parts not answered yet
        self.tools = []; self.pending = {}; self.notes = []; self.audio_end = 0.0; self.saying = 0; self.say_lock = asyncio.Lock(); self.say_gen = 0; self.silent = set(); self.says = {}; self.open_calls = {}; self.call_reuse = {}; self.call_owner = {}; self.call_taken = set()   # tools and says (from v2h); open_calls: TOOLS_ASYNC hand-offs waiting for their result
    # turn state lives in the core policy; these names stay for the protocol handlers and the logs
    reply = property(lambda self: self.tp.reply)
    in_utt = property(lambda self: self.tp.in_utt)
    gen = property(lambda self: self.tp.gen)
    t_sil = property(lambda self: self.tp.t_sil)
    max_pf = property(lambda self: self.tp.max_pf)
    def opt(self, k, d): return self.opts.get(k, d)
    def clear_utt(self): self.tp.in_utt = False; self.tp.utt = []; self.tp.voiced = 0; self.tp.sil_ms = 0.0
    async def send(self, **e):
        if getattr(self, "oai", False) and e.get("response_id"):   # OpenAI Realtime GA: audio and its transcript belong to one assistant item
            ty = e.get("type"); e.setdefault("item_id", "item_" + str(e["response_id"]))
            if ty == "response.output_text.delta":
                tr = dict(type="response.output_audio_transcript.delta", response_id=e["response_id"], item_id=e["item_id"], output_index=0, content_index=0, delta=e.get("delta", ""))
                try: await self.ws.send_str(json.dumps(tr))
                except Exception: pass
                if getattr(self, "sgl", False): return   # an SGLang-Omni client (SGLive) shows both kinds of text event, so it gets the one that server sends
            elif ty == "response.output_audio.done":
                try: await self.ws.send_str(json.dumps(dict(type="response.output_audio_transcript.done", response_id=e["response_id"], item_id=e["item_id"], output_index=0, content_index=0)))
                except Exception: pass
        if e.get("type") == "response.output_audio.delta" and getattr(self, "out_codec", None):   # telephony: 24 kHz pcm16 -> 8 kHz G.711
            x = np.concatenate([self.out_rest, np.frombuffer(base64.b64decode(e["delta"]), "<i2")]); n = len(x) // 3 * 3
            self.out_rest = x[n:]; y = x[:n].astype(np.float32).reshape(-1, 3).mean(1)
            e["delta"] = base64.b64encode(g711_enc(np.clip(y, -32768, 32767).astype(np.int16), self.out_codec)).decode()
        try: await self.ws.send_str(json.dumps(e))
        except Exception: pass
    def _apply(self, a):
        k = a[0]
        if k == "start":
            r = a[1]; fr0 = r.pop("frames0"); a64 = A64(wav64(np.concatenate(fr0)) if fr0 else ""); fr = getattr(self, "frame", None)
            if fr and time.monotonic() - fr[0] < VIS_TTL: a64.img = fr[1]
            if self.tp.heard: r["heard"] = " ".join(self.tp.heard)   # the sounds the user has already heard in this utterance: the reply goes on from them
            r["a64"] = a64; r["ev"] = asyncio.Event(); img = a64.img
            if img and len(a64) and self.opt("look_thr", LOOK_THR) >= 0: a64.img = None; r["look"] = asyncio.create_task(self.look(r, img))   # prepared without the frame while the question is out
            r["task"] = asyncio.create_task(self.run_reply(r))
        elif k == "stop":
            r, why = a[1], a[2]
            if r.get("look"): r["look"].cancel()
            if "task" in r and not r["task"].done(): r["why"] = why; r["task"].cancel()
        elif k == "ask":
            thr, gen, fr = a[1], a[2], a[3]; self.check_task = asyncio.create_task(self.check(thr, gen, wav64(np.concatenate(fr)) if fr else ""))
        elif k == "release":
            if a[1].get("look"): a[1]["look_due"] = time.monotonic()   # nothing is said, and no tool is called, before the look question is answered
            else: a[1]["ev"].set()
        elif k == "draft":
            if self.bc_task and not self.bc_task.done(): self.bc_task.cancel()
            self.bc_task = asyncio.create_task(self.listen(a[1], a[2]))
        elif k == "ask_side": self.side_task = asyncio.create_task(self.check_side(a[1], wav64(np.concatenate(a[2])) if a[2] else "", a[3]))
        elif k == "resume":   # side talk / a backchannel over a reply: it goes on from where it was cut
            r, cut = a[1], a[2]; r0 = cut["r"]; r["a64"] = r0["a64"]; r["ev"] = asyncio.Event(); r["ev"].set()
            if self.hist and self.hist[-1]["user"] is r0["a64"]: self.hist.pop()
            r["task"] = asyncio.create_task(self.run_reply(r))
            LOG.write(json.dumps(dict(ev="side_resume", why=self.tp.side_why, said=r["resume_said"][-80:], sid=getattr(self, "sid", None), ts=round(time.time(), 3)), ensure_ascii=False) + "\n"); LOG.flush()
        elif k == "long_voice":
            if self.saying and not getattr(self, "_say_cut_at", None) == a[1]:
                self._say_cut_at = a[1]; self.say_gen += 1   # the user speaks over a say: stop it (and the says queued behind it)
                LOG.write(json.dumps(dict(ev="say_barge", speech_ms=a[2])) + "\n"); LOG.flush()
        elif k == "drop_short":   # 12-09: a short sound while a reply was playing (shorter than BARGE_MS): not a barge-in, not a new turn
            LOG.write(json.dumps(dict(ev="barge_ignored", why=a[1], speech_ms=a[2], sid=getattr(self, "sid", None), ts=round(time.time(), 3))) + "\n"); LOG.flush()
    async def look(self, r, img):
        """the look question of a reply that is being prepared without the frame: when the picture is needed the reply is prepared again with it"""
        t = time.monotonic(); p = None
        try: p = await asyncio.wait_for(look_prob(self.s, r["a64"], self.last_said), LOOK_WAIT)
        except Exception: pass   # (a cancelled question is a CancelledError: it goes through)
        need = p is None or p >= self.opt("look_thr", LOOK_THR)
        if need and not r["task"].done():
            old = r["task"]; r["relook"] = True; r["why"] = "relook"; old.cancel(); await asyncio.gather(old, return_exceptions=True)
            r["relook"] = False; r.pop("why"); a = A64(str(r["a64"])); a.img = img; r["a64"] = a; r["task"] = asyncio.create_task(self.run_reply(r))
        r["look"] = None; due = r.get("look_due")
        if due: r["ev"].set()
        LOG.write(json.dumps(dict(ev="look", p=None if p is None else round(p, 3), img=need, held=round(time.monotonic() - due, 3) if due else 0, dt=round(time.monotonic() - t, 3), sid=getattr(self, "sid", None), ts=round(time.time(), 3))) + "\n"); LOG.flush()
    async def do(self, acts):
        for a in acts:
            if a[0] == "speech_started": await self.send(type="input_audio_buffer.speech_started")
            else: self._apply(a)
    def stop_reply(self, why):
        for a in self.tp.cancel(why): self._apply(a)
    async def feed(self, x):
        if self.manual:   # half duplex: the client ends the turn (input_audio_buffer.commit); no turn-taking here
            self.mbuf.append(x); n = sum(len(y) for y in self.mbuf)
            while n > 120 * SR and len(self.mbuf) > 1: n -= len(self.mbuf[0]); self.mbuf.pop(0)
            return
        if self.tp.c.backchannel:
            if self.tp.in_utt: BC_LOAD.talking(id(self))
            else: self.tp.bc_ok = BC_LOAD.ok(id(self))
        await self.do(self.tp.feed(x))
    def commit(self):
        """half duplex: the audio since the last commit becomes one user part"""
        x = trim_sil(np.concatenate(self.mbuf)) if self.mbuf else np.zeros(0, np.float32); self.mbuf = []
        if len(x) < int(0.1 * SR): return False
        self.parts.append(("audio", x)); return True
    def user_turn(self):
        """the pending user parts -> one user turn: base64 wav (audio only) or {"text", "audio"}; None if there is nothing"""
        au = [v for k, v in self.parts if k == "audio"]; tx = [v for k, v in self.parts if k == "text"]; self.parts = []
        a64 = wav64(np.concatenate(au)) if au else ""
        if not tx: return a64 or None
        return {"text": "\n".join(tx), "audio": a64}
    def start_now(self, u, why):
        """a reply right away (response.create, chat completions): no turn-taking, no speculative start"""
        now = time.monotonic(); r = dict(released=True, ev=asyncio.Event(), gen=self.tp.gen, a64=u, t0=now, t_rel=now, wait=0.0, why_rel=why); r["ev"].set()
        for a in self.tp.start_external(r): self._apply(a)
        r["task"] = asyncio.create_task(self.run_reply(r)); return r
    async def check(self, thr, gen, a64):
        t = time.monotonic()
        try: p, pb, ps = await turn_prob(self.s, a64, self.lang, self.last_said)
        except Exception as e:
            LOG.write(json.dumps(dict(ev="check_err", err=repr(e)[:200])) + "\n"); LOG.flush(); self.tp.answer(None, None, thr, gen); return
        LOG.write(json.dumps(dict(ev="check", p=round(p, 3), pb=round(pb, 3), ps=round(ps, 3), thr=thr, dt=round(time.monotonic() - t, 3), sil=round(time.monotonic() - self.tp.t_sil, 3), ok=gen == self.tp.gen, sid=getattr(self, "sid", None), ts=round(time.time(), 3))) + "\n"); LOG.flush()
        await self.do(self.tp.answer(p, pb, thr, gen, ps=ps, answered_before=bool(self.hist)))
    async def check_side(self, gen, a64, said):
        try: p, pb, ps = await turn_prob(self.s, a64, self.lang, (said or self.last_said) if SIDE_LIVE else self.last_said)
        except Exception: p, ps = None, 0.0
        LOG.write(json.dumps(dict(ev="side_gate", p=None if p is None else round(p, 3), ps=round(ps, 3), sid=getattr(self, "sid", None), ts=round(time.time(), 3))) + "\n"); LOG.flush()
        await self.do(self.tp.answer_side(p, ps, gen))
    async def listen(self, gen, frames):
        """BACKCHANNEL: the model's letter goes to the turn policy as soon as it is written; then its word is spoken, unless the user went on or the turn is taken"""
        t = time.monotonic(); info = dict(ev="listen", sid=getattr(self, "sid", None)); last = self.last_said; kind = ""; txt = ""; kept = None
        here = lambda: gen == self.tp.gen and self.tp.in_utt
        model = listener_letter(self.s, wav64(np.concatenate(BC.last_sentence(frames))), BC.note(last, self.sounds.recent))
        try:
            async for txt in model:
                if kind: continue
                kind = txt[0]; info.update(kind=kind, t_letter=round(time.monotonic() - t, 3)); await self.do(self.tp.listened(kind, gen))
                if kind not in BC.SOUND_KINDS or not here() or not self.sounds.due(kind, self.tp.speech_ms): return
                kept = self.sounds.take(kind, last)
                if kept: break
            if not kind: raise RuntimeError("no letter")
            if kept: word, x = kept; info["kept"] = True
            else:
                word = BC.parse(txt)[1]
                if not word or word in self.tp.heard or not here() or BC.out_of_place(word, last, self.lang): return   # the same sound twice in one utterance is one too many
                x = BC.trim(await self.sound(word))
                if len(x): self.sounds.keep(kind, word, x, last)
            if not len(x) or not here() or word in self.tp.heard: return
            self.sounds.made(word); self.tp.heard.append(word); r = self.reply
            if r is not None and not r.get("released"): r["heard"] = " ".join(self.tp.heard)
            info.update(word=word, t_sound=round(time.monotonic() - t, 3)); self.nresp += 1; rid = f"bc_{id(self) % 100000}_{self.nresp}"
            pcm = (np.clip(x * BC_GAIN, -1, 1) * 32767).astype("<i2").tobytes(); self.audio_end = max(time.monotonic(), self.audio_end) + len(pcm) / 48000
            mark = {"id": rid, "metadata": {"backchannel": True}}   # a client that counts replies can tell this is not one
            await self.send(type="response.created", response={**mark, "status": "in_progress"}); await self.send(type="response.output_text.delta", response_id=rid, delta=word)
            await self.send(type="response.output_audio.delta", response_id=rid, delta=base64.b64encode(fade_in(pcm)).decode())
            await self.send(type="response.output_audio.done", response_id=rid); await self.send(type="response.done", response={**mark, "status": "completed"})
        except Exception as e:
            info["err"] = repr(e)[:200]
            if not kind: await self.do(self.tp.listened(None, gen))   # back to the turn question
        finally:
            await model.aclose(); info["ts"] = round(time.time(), 3); LOG.write(json.dumps(info, ensure_ascii=False) + "\n"); LOG.flush()
    async def sound(self, text):
        """one short synthesis in the session voice -> float32 at 24 kHz"""
        tts = await self.s.ws_connect(TTS, max_msg_size=0); key = uuid.uuid4().hex[:16]; got = []; n = 0; voiced = 0.0; sil = 0.0
        try:
            await tts.send_str(json.dumps({"type": "session.config", "voice": getattr(self, "bvoice", None) or VOICE, "response_format": "pcm", "split_granularity": "none", "stream_audio": True, "non_streaming_mode": False, "max_new_tokens": 200}))
            if getattr(self, "voice", None):
                with open(os.path.join(MB, key + ".voice"), "w", encoding="utf-8") as f: f.write(self.voice)
            mb_put(key, text, True, len(text)); await tts.send_str(json.dumps({"type": "input.text", "text": "\u27e6S:%s\u27e7%s" % (key, text)})); await tts.send_str(json.dumps({"type": "input.done"}))
            while n < 1.6 * 24000 and not (voiced > 0.12 and sil > 0.25):   # the talker pads the end of a line with silence
                m = await asyncio.wait_for(tts.receive(), 5)
                if m.type == aiohttp.WSMsgType.BINARY:
                    x = np.frombuffer(m.data, "<i2").astype(np.float32) / 32768; got.append(x); n += len(x)
                    if len(x) and float(np.sqrt(np.mean(x * x))) >= 0.006: voiced += len(x) / 24000; sil = 0.0
                    else: sil += len(x) / 24000
                elif m.type != aiohttp.WSMsgType.TEXT or json.loads(m.data).get("type") in ("session.done", "error"): break
        finally: await tts.close()
        return np.concatenate(got) if got else np.zeros(0, np.float32)
    async def release(self, why): await self.do(self.tp.release_now(why))
    async def run_reply(self, r):
        s = self.s; a64 = r["a64"]; hist = list(self.hist); sysp = self.sysp or (SYS_BARE if BARE_DEFAULT else (SYS_ZH if self.lang == "zh" and SYS_ZH else SYS_EN))
        if SPEAK_X: sysp = sysp + "\n\n" + SPEAK_X
        if self.notes: sysp = sysp + "\n\n" + "\n".join(self.notes[-3:])
        _TS[0] += 1; st = dict(text="", ntok=0, closed=False, done=False, cut=False, sid="t%d" % _TS[0], emit=((lambda e: self.send(**e)) if (getattr(self, "tev", False) or os.environ.get("THOUGHT_EVENTS") == "1" or self.tools) else None)); tk = None; said = r.get("resume_said", ""); info = dict(ev="reply", resumed=bool(r.get("resume_said"))); tts = None; rid = None; sent = 0.0
        tfirst = bool(self.tools) and self.opt("tool_first", TOOL_FIRST and not self.opt("silent_tools", ()))
        quick = asyncio.create_task(tool_letter(s, hist, a64, self.tools, sysp)) if tfirst and self.opt("tool_quick", TOOL_QUICK) else None
        st.update(announce=asyncio.Event() if tfirst else None, base="", calls=[], tool_msgs=[], pending=self.pending, open_calls=self.open_calls, silent=self.silent, says=self.says, reuse=self.call_reuse, owner=self.call_owner, taken=self.call_taken, emit_std=True, tools=self.tools or None, sysp=sysp, lang=self.lang, released=r["ev"], direct_tools=self.opt("direct_tools", DIRECT_TOOLS), silent_tools=self.opt("silent_tools", set()))
        r["st"] = st
        if quick is not None: sysp = ((sysp or "") + "\n\n" + TOOL_NOTE.get(self.lang, TOOL_NOTE["en"]) % tool_lines(self.tools)).strip()   # the speaker never sees the tools' schemas: it is told what there is
        tsrc = self.tsysp or self.sysp   # the thinker's own instructions (extra_body.think_instructions) if given, else the speaker's
        if THINK_PERSONA and tsrc: st["tsys"] = [{"role": "system", "content": tsrc + ("\n\n" + ABOUT_REF if ABOUT_REF else "")}]
        elif BARE_DEFAULT: st["tsys"] = []
        SPKV.set(LM if (SPEAK_PERSONA_BASE and self.sysp) else None)
        try:
            lvl = 1
            if COWORK:
                if getattr(self, "pre_st", None): st.update(self.pre_st); st["tools"] = None; self.pre_st = None   # chat completions with tools: the thought is already complete
                tk = None if ((THINK_REL and TH > 1 and not self.tools) or st.get("done")) else asyncio.create_task(thinker(s, hist, a64, st)); pA = (await judge(s, a64)) if (TH <= 1 and not self.tools) else 0.0; lvl = 0 if pA >= TH else 1; info.update(pA=round(pA, 3))
                if lvl == 0 and tk is not None: tk.cancel(); tk = None
            else: lvl = 0
            info["level"] = lvl; buf_end = None; first = None; ncl = 0; seen = 0; started = False; fill = 0; held = False; nend = 0; pre = None; tdone = lambda: st["done"] or st["closed"]
            box = dict(key=None, text="", pt=None, last=0.0, fed=0.0, keys=[], nseg=0)
            async def ready():
                """BACKCHANNEL: waits for the turn. False when a sound was heard after this clause was written: it is written again, going on from that sound"""
                if not self.tp.c.backchannel: return True   # nothing to wait for here: start() waits for the turn itself
                while not r["ev"].is_set() and r.get("heard") == box["heard"]: await asyncio.sleep(0.01)
                return r.get("heard") == box["heard"]
            def lead_in(said_):
                """what the user has heard of this turn so far: the listener's sounds, then the reply"""
                h = r.get("heard"); return said_ if not h or box.get("told") else (h + " " + said_.lstrip()).strip()
            async def start():
                nonlocal started, tts, rid, tk
                if started: return
                started = True
                await r["ev"].wait()
                # LONG_HOLD: with character streaming the first sound comes ~0.1 s after the turn is taken, so every wrong take-over inside a long, multi-sentence
                # utterance becomes audible (before, the speech model needed ~0.6 s and most of them were withdrawn unheard). After a LONG utterance (>= LONG_S s)
                # the reply waits LONG_HOLD s before its first sound: if the user goes on, it is withdrawn silently and merged. Short questions are not delayed.
                # With BACKCHANNEL=1 the sounds do this work and LONG_HOLD may be 0; an utterance that gets none (machine busy, or the session turned them off) waits BC_OFF_HOLD s instead.
                lh = self.opt("long_hold", max(LONG_HOLD, BC_OFF_HOLD) if TCFG.backchannel and not self.tp.bc and r.get("frames") else LONG_HOLD)
                if lh > 0 and r.get("why_rel") != "heard" and isinstance(a64, str) and a64 and len(a64) * 3 / 4 / 32000 >= LONG_S: info["long_hold"] = lh; await asyncio.sleep(lh)
                self.nresp += 1; rid = f"resp_{id(self) % 100000}_{self.nresp}"; st["rid"] = rid; await self.send(type="response.created", response={"id": rid, "status": "in_progress"})
                info["spec_to_rel"] = round(r["t_rel"] - r["t0"], 3); info["rel_to_here"] = round(time.monotonic() - r["t_rel"], 3); t_c = time.monotonic()
                await tts_open()
                info["t_ttsconn"] = round(time.monotonic() - t_c, 3)
            async def tts_open():
                nonlocal tts
                tts = await s.ws_connect(TTS, max_msg_size=0); await tts.send_str(json.dumps({"type": "session.config", "voice": getattr(self, "bvoice", None) or VOICE, "response_format": "pcm", "split_granularity": "none", "stream_audio": True, "non_streaming_mode": False, "max_new_tokens": 4000}))
            async def pump():
                nonlocal first, buf_end, sent
                faded = FADE_MS <= 0
                while True:
                    m = await asyncio.wait_for(tts.receive(), 40)
                    if m.type == aiohttp.WSMsgType.BINARY:
                        if PAD_MAX > 0 and first is not None:   # v2h: a starved / finished talker pads with silence; past PAD_MAX s of it the padding is dropped (it only delays what comes next)
                            x_ = np.frombuffer(m.data, "<i2").astype(np.float32) / 32768
                            if len(x_) and float(np.sqrt(np.mean(x_ * x_))) < 0.006:
                                box["sil"] = box.get("sil", 0.0) + len(m.data) / 48000
                                if box["sil"] > PAD_MAX:
                                    if box.get("closing") and box["sil"] > PAD_MAX + 0.4: box["tail_cut"] = True; break   # the segment is closed and only padding is left: stop here (seg_close reopens the talker for the next segment)
                                    info["pad_drop"] = round(info.get("pad_drop", 0) + len(m.data) / 48000, 2); continue
                            else: box["sil"] = 0.0
                        now = time.monotonic()
                        if first is None: first = now; info["first_audio"] = round(first - r["t_rel"], 3); info["first_after_sil"] = round(first - r["t_rel"] + r["wait"], 3)
                        d = len(m.data) / 48000; buf_end = max(now, buf_end or now) + d; sent += d; r["sent"] = sent; box["last"] = now; self.audio_end = max(self.audio_end, buf_end)
                        data = m.data
                        if not faded: data = fade_in(data); faded = True
                        await self.send(type="response.output_audio.delta", response_id=rid, delta=base64.b64encode(data).decode())
                    elif m.type == aiohttp.WSMsgType.TEXT:
                        if json.loads(m.data).get("type") in ("session.done", "error"): break
                    else: break
            async def u_set(text, piece_done):
                """the utterance text so far. piece_done: the text ends at a clause end and may be spoken to its last character. False = too short to open."""
                if box["key"] is None:
                    ini = cs_first(text, piece_done)
                    if ini is None: return False
                    await start()
                    if box.pop("tts_dead", False): await tts_open()
                    key = uuid.uuid4().hex[:16]; box["keys"].append(key); box["nseg"] += 1
                    if getattr(self, "voice", None):   # voice_clone 12-08: the talker reads the cloned voice of this synthesis from <key>.voice
                        with open(os.path.join(MB, key + ".voice"), "w", encoding="utf-8") as _vf: _vf.write(self.voice)
                    mb_put(key, text, False, len(text) if piece_done else len(ini)); box.update(key=key, text=text, fed=time.monotonic())
                    await tts.send_str(json.dumps({"type": "input.text", "text": "\u27e6S:%s\u27e7%s" % (key, ini)})); await tts.send_str(json.dumps({"type": "input.done"})); box["pt"] = asyncio.create_task(pump()); return True
                mb_put(box["key"], text, False, len(text) if piece_done else 0); box.update(text=text, fed=time.monotonic()); return True
            async def seg_close():
                """end the running synthesis (before a deliberate wait, and at the end): the talker finishes the sentence and sends all its audio"""
                if box["key"] is None: return
                mb_put(box["key"], box["text"], True, len(box["text"])); pt = box["pt"]; box.update(key=None, text="", pt=None, closing=True)
                try: await pt
                finally: box["closing"] = False
                if box.pop("tail_cut", False):
                    info["tail_cut"] = info.get("tail_cut", 0) + 1
                    try: await tts.close()
                    except Exception: pass
                    box["tts_dead"] = True
            async def settle():
                """the talker is many times faster than real time: give the audio of what was just written time to arrive, so the playback clock is right"""
                t_ = time.monotonic()
                while time.monotonic() - t_ < 2.5 and time.monotonic() - max(box["last"], box["fed"]) < 0.25: await asyncio.sleep(0.02)
            glive = lambda: HOLDC and lvl == 1 and not held and not tdone()
            async def clause(reasoning, said_, max_new):
                """One clause of the speaker, streamed into the talker while it is written. Returns (text, eos, spoken here?).
                Guards: a clause that trips a guard before any of it went to the talker is not spoken (the caller holds it, as before). If the guard trips
                after its first words are already on their way, the clause stops in front of the guarded word and the caller buys time from there."""
                op = box.get("open", "") if not said_.strip() else ""   # TOOL_QUICK: the first words of the reply
                msgs = ([{"role": "system", "content": sysp}] if sysp else []) + hist_msgs(hist, False) + [{"role": "user", "content": UC(a64)}, {"role": "assistant", "reasoning": reasoning, "content": lead_in(said_ + op)}]
                if box.get("ask"): msgs[-1:] = [{"role": "assistant", "content": said_[: box["at"]].strip()}, {"role": "user", "content": TOOL_ASK.get(self.lang, TOOL_ASK["en"])}, {"role": "assistant", "reasoning": reasoning, "content": said_[box["at"]:]}]
                body = dict(model=(SPKV.get() or SPK), messages=msgs, temperature=0, max_tokens=max_new, stream=True, add_generation_prompt=False, chat_template_kwargs={"enable_thinking": False, "prefill_last": True})
                txt = op; eos = False; on = False; blocked = False; cur = ""; m = None; base = box["text"]
                async with s.post(U, json=body) as resp:
                    async for line in resp.content:
                        x = line.decode().strip()
                        if x.startswith("{") and '"error"' in x: raise RuntimeError(x[:200])
                        if not x.startswith("data:") or x[5:].strip() == "[DONE]": continue
                        j = json.loads(x[5:])
                        if "choices" not in j: raise RuntimeError(str(j)[:200])
                        for c in j["choices"]:
                            txt += (c.get("delta") or {}).get("content") or ""
                            if c.get("finish_reason") == "stop": eos = True
                        if box.get("lstrip"): txt = LSTRIP.sub("", txt)   # the first words of a new response (after a tool call) never start with the previous sentence's punctuation
                        lead = len(txt) - len(txt.lstrip()); m = cutm(txt, lead, MINW if said_.strip() else FMINW)
                        cur = txt[: m.end()] if m else txt; g = guard_hit(cur, bool(self.tools) and not box.get("cannot")) if glive() else None
                        if self.tools:   # tool markup is never spoken, whether or not the guards are live
                            tm = tool_mark(cur, self.tools)
                            if tm is not None and (g is None or tm < g): g = tm; info["tool_mark_cut"] = 1
                        if not on:
                            if g is not None: blocked = True
                            elif not blocked and (m is not None or not glive() or not WHOLE_G) and cs_first(CLEAN(cur), bool(m)) is not None:   # WHOLE_G: while the guards are live (thought not complete) a clause is checked whole before any of it is spoken, as before; character streaming starts once the thought is in
                                if not started:
                                    if not await ready(): return "", False, "again"
                                    await start(); g = guard_hit(cur, bool(self.tools) and not box.get("cannot")) if glive() else None
                                if g is None: on = await u_set(JOIN(base, CLEAN(cur)), bool(m))
                                else: blocked = True
                        elif g is not None:
                            cur = cur[:g]; await u_set(JOIN(base, CLEAN(cur)), True); eos = False; info["gcut"] = info.get("gcut", 0) + 1; box["gc"] = True; txt = cur; m = None; break
                        else: await u_set(JOIN(base, CLEAN(cur)), bool(m))
                        if m: break
                if m and m.end() < len(txt): eos = False
                txt = cur
                if on and not m: await u_set(JOIN(base, CLEAN(txt)), True)
                return txt, eos, on
            if THINK_FIRST and lvl == 1:
                while not tdone(): await asyncio.sleep(0.03)
            nempty = 0
            # how much speech is still to be played: the audio already received, or (the talker holds back up to a chunk, and short clauses fit inside it) the estimated length of everything written so far
            est = lambda t: sum(0.22 if ord(c) > 0x2E80 else 0.065 for c in t)
            rem = lambda: max(buf_end or 0.0, (first or time.monotonic()) + est(said)) - time.monotonic()
            ncall0 = 0; nprog = 0; tw1 = False
            for i in range(80):
                spoke = False; box["heard"] = r.get("heard")
                while self.saying: await asyncio.sleep(0.03)   # a say (device cue) is playing: wait for it
                if st.get("announce") is not None and lvl == 1 and not started and not said and "tool_first" not in info and quick is not None and "quick" not in info:
                    try: info["quick"] = await asyncio.wait_for(asyncio.shield(quick), 1.5)
                    except Exception: info["quick"] = "?"
                    info["t_quick"] = round(time.monotonic() - r["t0"], 3)
                    if info["quick"] in ("A", "B", "C"):
                        box["open"] = TOOL_START.get(self.lang, TOOL_START["en"]).get(info["quick"], ""); info["tool_first"] = False; st["announce"].set()
                        if info["quick"] == "C": box["cannot"] = True; sysp += "\n\n" + TOOL_NONE.get(self.lang, TOOL_NONE["en"])   # it says so at once: the guard that holds back refusals is for calls that may still come
                if st.get("announce") is not None and lvl == 1 and not started and not said and "tool_first" not in info:
                    while not tdone() and not st.get("calling"): await asyncio.sleep(0.03)
                    info["tool_first"] = bool(st.get("calling")); fl = TFILL.get(self.lang, TFILL["en"])
                    if st.get("calling") and fl:
                        sp_ = "" if self.lang == "zh" else " "; await start(); said += fl + sp_; r["said"] = said; ncl += 1; await self.send(type="response.output_text.delta", response_id=rid, delta=fl + sp_); await u_set(fl, True)
                    st["announce"].set()
                    while st.get("calling") and not tdone() and not (st["calls"] and fl): await asyncio.sleep(0.03)   # no line: quiet until the result
                if self.tools and lvl == 1 and started and not tdone() and (st["calls"] or TQUIET < 0 or (not tw1 and said.rstrip()[-1:] in "，。！？；：…,.!?;:")):
                    tw1 = True   # the decision wait after the opening happens once, at the end of a phrase (the first clause can stop mid-phrase: "我查一下北京明天的天气|情况")
                    # tool mode: after the opening clause the speaker waits for the thinker's tool decision while the opening plays. No call by the time the
                    # opening has played out (+TQUIET s): the reply goes on as usual (guards on). Once a call is made the speaker says nothing more until the result
                    # (no invented results); the call closes this response, the answer comes as a new response (as OpenAI Realtime clients expect).
                    t_h = time.monotonic(); r["quiet"] = True
                    await seg_close()   # the opening plays to its end while the thinker decides (an open synthesis holds its last characters back)
                    while not tdone() and time.monotonic() - t_h < self.opt("twait", TWAIT):
                        if not st["calls"] and TQUIET >= 0 and (buf_end is None or buf_end - time.monotonic() < LEAD - TQUIET): break
                        if rid is not None and len(st["calls"]) > ncall0:
                            ncall0 = len(st["calls"]); await seg_close(); r["quiet"] = True
                            while buf_end is not None and buf_end - time.monotonic() > 0.05: await asyncio.sleep(0.05)
                            await self.send(type="response.output_audio.done", response_id=rid); await self.send(type="response.done", response={"id": rid, "status": "completed"})
                            info["split"] = info.get("split", 0) + 1; box["lstrip"] = True; rid = None; started = False; buf_end = None; first = None
                            if tts is not None: await tts.close(); tts = None
                        if PROG_SAY_S > 0 and nprog < 1 and time.monotonic() - max(self.audio_end, t_h) > PROG_SAY_S and not self.saying:
                            nprog += 1; asyncio.create_task(self.say(PROG_SAY.get(self.lang, PROG_SAY["en"]), hist_add=False))
                        await asyncio.sleep(0.05)
                    r["quiet"] = False; info.setdefault("twaits", []).append(round(time.monotonic() - t_h, 2)); info["twait_s"] = round(info.get("twait_s", 0) + time.monotonic() - t_h, 2)
                    while self.saying: await asyncio.sleep(0.03)
                if i > 0:
                    if SEG_LEAD > 0 and box["key"] is not None and buf_end is not None and buf_end - time.monotonic() > LEAD + SEG_LEAD:
                        await seg_close()   # rel6: the speech model would sit without text until the next clause is written: close the synthesis instead (a starved model drops or garbles the text that follows)
                    while buf_end is not None and buf_end - time.monotonic() > LEAD: await asyncio.sleep(0.02)
                seen = st["ntok"]; is_fill = False
                if st["calls"] and tdone(): box.setdefault("at", len(said))   # what had been said when the result came
                if st.get("say_direct") and tdone():   # v2h: the back office's script (handoff 【说】) is said verbatim, a sentence per clause (long scripts: SEG_MAX segments)
                    sd = st.pop("say_direct").strip()
                    if not re.search(r"[。！？.!?…]$", sd): sd += "。" if self.lang == "zh" else "."
                    st["say_q"] = [x for x in re.split(r"(?<=[。！？!?；;…])", sd) if x.strip()]; info["say_direct"] = len(st["say_q"])
                if st.get("say_q") and tdone():
                    txt = st["say_q"].pop(0); eos = not st["say_q"]; pre = None
                    if not said.strip() or said.rstrip()[-1:] in "。！？!?；;…，,": txt = txt.lstrip()
                elif pre: ftxt, _ = await speak(s, sysp, hist, a64, tb(st, lvl), lead_in(said + pre), 30, True); txt = pre + ftxt; eos = False; pre = None; is_fill = True
                else:
                    for k in range(4):
                        try: txt, eos, spoke = await clause(tb(st, lvl), said, 60); break
                        except RuntimeError as e:
                            if "500" not in str(e) or k == 3 or box["text"] != "" : raise
                            await asyncio.sleep(0.02)
                if "t_c1" not in info: info["t_c1"] = round(time.monotonic() - r["t0"], 3)   # timing probe: first clause ready, counted from the speculative start
                if spoke == "again": spoke = False; continue
                if not txt.strip() and not started and r.get("heard") and not box.get("told"):
                    # after the sound alone the speaker takes the turn for done: it is told what it said instead of writing on from it
                    box["told"] = True; sysp = (sysp or "") + f"\n\nWhile the user was speaking you already said: {r['heard']} Now go on with the reply itself; do not acknowledge again and do not repeat it."; continue
                if not txt.strip() and (tfirst or st.get("direct")) and box.get("at") == len(said) and not box.get("ask") and not st["text"].endswith(SILENT_END):
                    # "Let me check the news." is a whole sentence, so the speaker can take its reply for finished when the result comes: it is told once that the user is still
                    # waiting for it, and if that does not help it is asked for it. A reply never ends with a result that was not told.
                    if box.get("tell"): box["ask"] = True; info["tell"] = 2; continue
                    box["tell"] = True; info["tell"] = 1; sysp = (sysp or "") + "\n\n" + TOOL_TELL.get(self.lang, TOOL_TELL["en"]); continue
                if not txt.strip() and not started and (nempty < 3 or (not tdone() and nempty < 4)):
                    # The speaker wrote nothing as its very first clause (seen with early speculation: the audio stops right after a word). This is not an answer:
                    # wait until the turn is really taken, give the thought a moment, and write again. A reply that never started is never reported as completed.
                    nempty += 1; info["empty_first"] = nempty; await r["ev"].wait(); t_h = time.monotonic()
                    # After three empty clauses the thought itself is awaited (at most END_MAX s): a speaker that waits for the thinker writes nothing until it has something to say,
                    # and ending the reply here would cut the thought before it calls a tool.
                    while not tdone() and (st["ntok"] <= seen or nempty > 3) and time.monotonic() - t_h < (1.5 if nempty <= 3 else END_MAX): await asyncio.sleep(0.03)
                    continue
                if not txt.strip():
                    # ENDW: the speaker has nothing more to say but the thinking is not complete: the reply does not end here; wait (at most END_MAX s) for the thought, then go on.
                    if ENDW and lvl == 1 and started and not tdone() and nend < 2:
                        nend = 2; await seg_close(); t_h = time.monotonic()
                        while not tdone() and time.monotonic() - t_h < END_MAX: await asyncio.sleep(0.05)
                        info["endwait_s"] = round(time.monotonic() - t_h, 2); continue
                    break
                if not spoke and HOLDC and lvl == 1 and not held and not (st["done"] or st["closed"]) and (CONC.search(txt) or (VG and VERD.search(txt)) or (VGN and NUMW.search(txt)) or (self.tools and not box.get("cannot") and TOOLNEG.search(txt))):
                    # the speaker reached its conclusion sentence before the thinking has finished: it does not say it yet. First it buys time out loud (a short filler it writes itself),
                    # then, if the thought is still not complete, it waits at most HOLD_MAX seconds and writes the sentence again with the thought it has by then.
                    # audio is still playing: wait for the thought in silence first; the filler is only for when the voice would otherwise stop
                    if QUIET > 0 and not tdone() and rem() > QUIET:
                        await seg_close()   # end the running synthesis before waiting in silence: a starved speech model drifts into silence and drops the sentence written after the wait
                        while not tdone() and rem() > QUIET: await asyncio.sleep(0.03)
                    if tdone(): continue
                    F_ = FILL.get(self.lang, FILL["en"])
                    if fill < len(F_) and not self.tools:   # tool mode: no self-written filler (it invents results); hold quietly for the thought / tool call
                        ftxt, _ = await speak(s, sysp, hist, a64, tb(st, lvl), lead_in(said + F_[fill]), 30, True); txt = F_[fill] + ftxt; eos = False; fill += 1; is_fill = True
                        mc, fo = self.opt("meta_cut", META_CUT), self.opt("fill_once", FILL_ONCE)
                        if (mc and META_RE.search(ftxt)) or (fo and FNORM(txt) in self.fills_used):
                            # the filler would go on about the instructions (META_CUT), or this session already heard it (FILL_ONCE): hold quietly instead (no filler)
                            if mc and META_RE.search(ftxt): info["meta_cut"] = info.get("meta_cut", 0) + 1; info.setdefault("meta_text", []).append(ftxt[:80])
                            else: info["fill_rep"] = info.get("fill_rep", 0) + 1
                            await seg_close(); t_h = time.monotonic(); held = True
                            while not (st["done"] or st["closed"]) and time.monotonic() - t_h < HOLD_MAX: await asyncio.sleep(0.05)
                            info["held_s"] = round(time.monotonic() - t_h, 2); continue
                        if CONC.search(txt) or (VG and VERD.search(txt)) or (VGN and NUMW.search(txt)) or (self.tools and not box.get("cannot") and TOOLNEG.search(txt)): continue
                    else:
                        await seg_close(); t_h = time.monotonic(); held = True
                        while not (st["done"] or st["closed"]) and not (self.tools and st["calls"]) and time.monotonic() - t_h < (self.opt("twait", TWAIT) if self.tools else HOLD_MAX): await asyncio.sleep(0.05)
                        if self.tools and st["calls"]: held = False   # a call is on its way: the TWAIT path takes over (the guards stay on)
                        info["held_s"] = round(time.monotonic() - t_h, 2); continue
                if self.tools and tool_mark(txt, self.tools) is not None:   # a whole clause that is a tool call (it was not streamed): drop it, the reply goes on
                    info["tool_mark_drop"] = info.get("tool_mark_drop", 0) + 1; continue
                if self.tools and self.opt("dedupe", False) and len(FNORM(txt)) > 8 and FNORM(txt) in FNORM(said):   # opt-in: a clause this reply already said (the speaker repeating itself after a tool wait) ends the reply
                    info["dup_cut"] = info.get("dup_cut", 0) + 1; break
                if not started and not await ready(): continue
                await start()
                if txt.strip(): box.pop("lstrip", None)
                if is_fill:
                    r.setdefault("fills", []).append(txt); self.fills_used.add(FNORM(txt))
                said += txt; r["said"] = said; ncl += 1; await self.send(type="response.output_text.delta", response_id=rid, delta=txt)
                spoken = re.sub(r"[*#_`~]" if TAGS else r"[*#_`~>]", "", txt).strip()
                if spoken:
                    if not spoke: await u_set(JOIN(box["text"], spoken), True)
                    if not (NOSETTLE1 and ncl == 1): await settle()
                if box.pop("gc", False) and not tdone():
                    # the guard stopped this clause in front of a number / conclusion while its first words were already spoken: pause there (no filler),
                    # wait for the thought (at most HOLD_MAX s), then the sentence goes on with the thought it has by then
                    # (the guards stay on: if the thought is still not complete after this pause, the next clause is held the usual way: fillers first, then the wait)
                    await seg_close(); t_h = time.monotonic()
                    while not tdone() and time.monotonic() - t_h < HOLD_MAX: await asyncio.sleep(0.05)
                    info["gwait_s"] = round(info.get("gwait_s", 0) + time.monotonic() - t_h, 2)
                if SEG_MAX > 0 and box["key"] is not None and len(box["text"]) >= SEG_MAX and not box.get("gc"):
                    await seg_close()   # rel7 (with the marketing line): one synthesis of more than ~SEG_MAX characters becomes unstable (the end is skipped or cut); close it at this clause end, the next clause opens a new one
                if "answer is" in txt.lower() and "t_answer" not in info: info["t_answer"] = round((buf_end or time.monotonic()) - r["t_rel"], 2)
                if eos and ENDW and lvl == 1 and not tdone() and nend < 2 and len(said) < 2500:
                    # the speaker closed its reply before the thinking finished: first a short filler it writes itself, then wait for the thought and continue
                    if QUIET > 0 and not tdone() and rem() > QUIET:
                        await seg_close()   # end the running synthesis before waiting in silence: a starved speech model drifts into silence and drops the sentence written after the wait
                        while not tdone() and rem() > QUIET: await asyncio.sleep(0.03)
                    if tdone(): nend = 2; info["quiet_end"] = 1; continue   # the thought arrived while the reply was still being played: no filler, the speaker gets one more look with the complete thought
                    nend += 1
                    if self.tools and nend == 1: nend = 2   # tool mode: no self-written filler ("让我…" invents things while a tool may be on its way); wait quietly, the TWAIT / PROG_SAY path covers long waits
                    if nend == 1: pre = FILL.get(self.lang, FILL["en"])[0]
                    else:
                        await seg_close(); t_h = time.monotonic()
                        while not tdone() and not (self.tools and st["calls"]) and time.monotonic() - t_h < END_MAX: await asyncio.sleep(0.05)
                        info["endwait_s"] = round(time.monotonic() - t_h, 2)
                    continue
                if eos or len(said) > 2500: break
            await seg_close(); info["nseg"] = box["nseg"]
            drop_used_calls(self.call_reuse, st, completed=True)
            info.update(status="completed", nend=nend, fill=fill, clauses=ncl, thought_tokens=st["ntok"], seen_last=seen, cut=st["cut"], speech_s=round(sent, 2))
            if st.get("t_done"): info["t_thought_done"] = round(st["t_done"] - r["t_rel"], 2)
            if rid: await self.send(type="response.output_audio.done", response_id=rid); await self.send(type="response.done", response={"id": rid, "status": "completed"})
        except asyncio.CancelledError:
            info.update(status="cancelled:" + str(r.get("why"))); st["gone"] = r.get("why") if r.get("released") and said.strip() and not r.get("merged") else "withdrawn"
            if rid: await self.send(type="response.done", response={"id": rid, "status": "cancelled"})
        except Exception as e:
            info.update(status="error", err=repr(e)[:300])
            if rid: await self.send(type="response.done", response={"id": rid, "status": "failed"})
        finally:
            if quick is not None and not quick.done(): quick.cancel()
            if tk is not None and not tk.done(): tk.cancel()
            try:
                if box["pt"] is not None and not box["pt"].done(): box["pt"].cancel()
                for k_ in box["keys"]: mb_put(k_, "", True)   # interrupted: tell the talker the text is complete
                mb_sweep()
            except Exception: pass
            if tts is not None: await tts.close()
            if r.get("released") and said.strip() and not r.get("merged"):
                htxt = (r["heard"] + " " + said.strip()) if r.get("heard") else said
                if not self.opt("fill_hist", FILL_HIST):
                    for f_ in r.get("fills", []): htxt = htxt.replace(f_, "", 1)
                self.hist.append({"user": a64, "text": (htxt + "".join(r.get("say_extra", []))).strip(), "tool_msgs": st.get("tool_msgs") or []}); self.last_said = said.strip()
            if not r.get("relook"): self.tp.reply_done(r)   # relook: this reply is being prepared again with the camera frame
            info.update(gw=GW_VERSION, wait=r.get("wait"), why=r.get("why_rel"), merged=bool(r.get("merged")), user_sec=round(len(base64.b64decode(a64)) / 32000, 1) if isinstance(a64, str) and a64 else 0, text_in=(a64.get("text") or "")[:200] if isinstance(a64, dict) else None, reply=said[:600], thought=st["text"][-400:], ts=round(time.time(), 3), sid=getattr(self, "sid", None), lang=self.lang, max_pf=round(self.max_pf, 3), calls=[{k: v for k, v in c.items()} for c in st.get("calls", [])]); LOG.write(json.dumps(info, ensure_ascii=False) + "\n"); LOG.flush()
async def _sess_late(self, cl, out):
    """TOOL_LATE: the result of a call whose reply the user spoke over. It is told once nobody is speaking, unless a later reply took the call over or the user no longer wants it."""
    t = time.monotonic(); cid = cl["call_id"]; info = dict(ev="tool_late", call_id=cid, name=cl["name"], sid=getattr(self, "sid", None))
    def busy():
        r = self.reply; x = (r or {}).get("st")
        if self.tp.in_utt: return True
        return r is not None and "task" in r and not r["task"].done() and (not r.get("released") or x is None or not (x["done"] or x["closed"] or x["calls"]))   # that reply may still make the same call
    try:
        for _ in range(3):
            while busy() and time.monotonic() - t < 60: await asyncio.sleep(0.05)
            if busy() or cid in self.call_taken: info["drop"] = "taken" if cid in self.call_taken else "busy"; return
            r = self.reply; gen = self.tp.gen; msgs = hist_msgs(self.hist, False)
            if r is not None and "task" in r and not r["task"].done() and r.get("a64"): msgs += [{"role": "user", "content": UC(r["a64"])}, {"role": "assistant", "content": r.get("said") or "…"}]
            msgs = ([{"role": "system", "content": self.sysp}] if self.sysp else []) + msgs + [{"role": "user", "content": TOOL_LATE_Q.get(self.lang, TOOL_LATE_Q["en"]) % (json.dumps({"name": cl["name"], "arguments": cl["arguments"]}, ensure_ascii=False)[:600], out[:1500])}]
            j = await post(self.s, dict(model=LM, temperature=0, max_tokens=200, chat_template_kwargs={"enable_thinking": False}, messages=msgs))
            txt = CLEAN((j["choices"][0]["message"].get("content") or "").strip()).strip(); info["text"] = txt[:200]
            if not txt or re.match(r"NO\b|<", txt) or tool_mark(txt, self.tools) is not None: info["drop"] = "not wanted"; return
            def talking():   # a reply that is writing or speaking goes first; one that waits quietly (for its own tool) lets this in between, and starts only after it
                r = self.reply; return r is not None and r.get("released") and "task" in r and not r["task"].done() and not r.get("quiet")
            while talking() and gen == self.tp.gen and time.monotonic() - t < 60: await asyncio.sleep(0.03)
            if gen == self.tp.gen and not self.tp.in_utt: await self.say(txt); return   # the user went on meanwhile: look again at what they want
        info["drop"] = "user went on"
    except Exception as e: info["err"] = repr(e)[:200]
    finally: info["dt"] = round(time.monotonic() - t, 2); LOG.write(json.dumps(info, ensure_ascii=False) + "\n"); LOG.flush()
Sess.late = _sess_late
_SAY_SPLIT = re.compile(r"(?<=[。！？!?…；;\n])")
def say_segments(text, n=None):
    """sentence groups of at most n characters (one talker synthesis each: a single synthesis of several hundred characters skips or cuts its end)"""
    n = n or (SEG_MAX if SEG_MAX > 0 else 150); segs = []; cur = ""
    for x in _SAY_SPLIT.split(text):
        if cur and len(cur) + len(x) > n: segs.append(cur); cur = ""
        cur += x
    if cur.strip(): segs.append(cur)
    return [x.strip() for x in segs if x.strip()]
_say_est = lambda t: sum(0.22 if ord(c) > 0x2E80 else 0.065 for c in t)
async def _sess_say(self, text, hist_add=True):
    """say a text verbatim in the session voice, after the audio already queued; its own response (harness: device SPEAK, tool cues, verbatim delegation results)"""
    text = re.sub(r"\s*[\r\n]+\s*", "", (text or "").strip())
    if not text: return
    gen = self.say_gen   # the user speaking over a say (see feed) bumps say_gen: this say and the ones queued behind it stop
    async with self.say_lock:
        if gen != self.say_gen:
            LOG.write(json.dumps(dict(ev="say_dropped", text=text[:60]), ensure_ascii=False) + "\n"); LOG.flush(); return
        self.saying += 1; tts = None; rid = None; nb = 0; cut = False
        try:
            while self.audio_end - time.monotonic() > 0.05: await asyncio.sleep(0.03)
            r = self.reply
            while r is not None and r.get("released") and not r.get("quiet") and not r["task"].done() and time.monotonic() - self.audio_end < 0.6:
                await asyncio.sleep(0.05)   # a reply is speaking right now: let its current audio finish
            self.nresp += 1; rid = f"say_{id(self) % 100000}_{self.nresp}"; await self.send(type="response.created", response={"id": rid, "status": "in_progress"})
            await self.send(type="response.output_text.delta", response_id=rid, delta=text)
            said = ""
            for seg in say_segments(text):
                if gen != self.say_gen: cut = True; break
                while self.audio_end - time.monotonic() > 8.0 and gen == self.say_gen: await asyncio.sleep(0.1)   # the talker is several times faster than real time: stay at most ~8 s ahead of the playback, so a barge-in wastes little
                tts = await self.s.ws_connect(TTS, max_msg_size=0)
                await tts.send_str(json.dumps({"type": "session.config", "voice": getattr(self, "bvoice", None) or VOICE, "response_format": "pcm", "split_granularity": "none", "stream_audio": True, "non_streaming_mode": False, "max_new_tokens": 4000}))
                key = uuid.uuid4().hex[:16]
                if getattr(self, "voice", None):
                    with open(os.path.join(MB, key + ".voice"), "w", encoding="utf-8") as _vf: _vf.write(self.voice)
                mb_put(key, seg, True, len(seg)); await tts.send_str(json.dumps({"type": "input.text", "text": "\u27e6S:%s\u27e7%s" % (key, seg)})); await tts.send_str(json.dumps({"type": "input.done"}))
                held = []; vs = 0.0; sil = 0.0; need = 0.6 * _say_est(seg); sfaded = FADE_MS <= 0
                # the talker pads the end of a line with seconds of silence: silent chunks are held and only sent if voice follows; past PAD_MAX s of silence the rest is dropped.
                # The segment ends at the talker's done, or after SAY_TAIL s of silence once the speech is about as long as its text (never on a pause in the middle).
                while True:
                    if gen != self.say_gen: cut = True; break
                    m = await asyncio.wait_for(tts.receive(), 40)
                    if m.type == aiohttp.WSMsgType.BINARY:
                        d = len(m.data) / 48000; x = np.frombuffer(m.data, "<i2").astype(np.float32) / 32768
                        if len(x) and float(np.sqrt(np.mean(x * x))) < 0.006:
                            sil += d
                            if sil <= max(PAD_MAX, 0.8): held.append(m.data)
                            if vs >= need and sil > SAY_TAIL: break
                            continue
                        vs += d; sil = 0.0
                        for c in held + [m.data]:
                            if not sfaded: c = fade_in(c); sfaded = True
                            now = time.monotonic(); self.audio_end = max(now, self.audio_end) + len(c) / 48000; nb += len(c)
                            await self.send(type="response.output_audio.delta", response_id=rid, delta=base64.b64encode(c).decode())
                        held = []
                    elif m.type == aiohttp.WSMsgType.TEXT:
                        if json.loads(m.data).get("type") in ("session.done", "error"): break
                    else: break
                try: await tts.close()
                except Exception: pass
                tts = None
                if cut: break
                said += seg
            if cut: self.audio_end = min(self.audio_end, time.monotonic())   # a stopped say (client cancel, or the user spoke over it): the audio sent ahead is not played, so the next say / reply does not wait for it
            await self.send(type="response.output_audio.done", response_id=rid); await self.send(type="response.done", response={"id": rid, "status": "cancelled" if cut else "completed"})
            if hist_add and said:
                r = self.reply
                if r is not None and r.get("released"): r.setdefault("say_extra", []).append(said)
                elif self.hist: self.hist[-1]["text"] = (self.hist[-1]["text"] + " " + said).strip()
            LOG.write(json.dumps(dict(ev="say", text=text[:200], chars=len(text), said_chars=len(said), cut=cut, audio_s=round(nb / 48000, 2)), ensure_ascii=False) + "\n"); LOG.flush()
        except Exception as e:
            LOG.write(json.dumps(dict(ev="say_err", err=repr(e)[:200])) + "\n"); LOG.flush()
            if rid: await self.send(type="response.done", response={"id": rid, "status": "failed"})
        finally:
            self.saying -= 1
            if tts is not None:
                try: await tts.close()
                except Exception: pass
Sess.say = _sess_say
BENIGN_EV = {"conversation.item.truncate", "conversation.item.delete", "conversation.item.retrieve", "output_audio_buffer.clear", "input_audio_buffer.clear_all", "session.heartbeat"}   # session.heartbeat: keep-alive some API gateways send every ~20 s (12-16: each one got an error)
async def realtime(req):
    ws = web.WebSocketResponse(max_msg_size=0); await ws.prepare(req); se = Sess(ws, req.app); se.sid = req.headers.get("X-Studio-Session") or f"sess_{id(se)}"; await se.send(type="session.created", session={"id": f"sess_{id(se)}"})
    try:
        async for m in ws:
            if m.type != aiohttp.WSMsgType.TEXT: continue
            try: e = json.loads(m.data)
            except ValueError: await se.send(type="error", error={"type": "invalid_request_error", "code": "invalid_json", "message": "the event is not valid JSON"}); continue
            if not isinstance(e, dict): await se.send(type="error", error={"type": "invalid_request_error", "code": "invalid_event", "message": "an event must be a JSON object"}); continue
            ty = e.get("type")
            try:   # (open package 12-11) a bad event gets an error event; the session stays open
                if e.get("type") == "session.update" and isinstance((e.get("session") or {}).get("sglang"), dict): se.sgl = True
                e = sglang_event(e); ty = e.get("type")
                if ty == "conversation.item.create" and (e.get("item") or {}).get("type") == "function_call_output":   # the OpenAI Realtime form of a tool result
                    it = e["item"]; e = dict(type="tool_result", call_id=it.get("call_id"), output=it.get("output", ""), **{k: it[k] for k in ("say", "speak") if k in it}); ty = "tool_result"
                    await se.send(type="conversation.item.created", item={"id": it.get("id") or "item_" + uuid.uuid4().hex[:12], "type": "function_call_output", "call_id": it.get("call_id"), "output": str(it.get("output", ""))})
                if ty == "session.update":
                    x = e.get("session") or {}; eb = x.get("extra_body") or {}
                    if "language" in eb or not getattr(se, "updated", False):   # 12-19: a later update without a language (new instructions only) keeps the session's
                        se.lang = str(eb.get("language") or "en")[:2]; se.lang = se.lang if se.lang in ("en", "zh") else "en"
                    se.updated = True
                    if "think_instructions" in eb: se.tsysp = eb.get("think_instructions") or None
                    if isinstance(eb.get("engine"), dict):   # 12-18: per-session engine options (engine_opts)
                        se.opts = engine_opts(eb["engine"], se.opts)
                        if "vad_k" in se.opts or "fallback" in se.opts or "backchannel" in se.opts:   # the turn policy keeps its state; only its thresholds change
                            c_ = copy.copy(TCFG); c_.vad_k = se.opts.get("vad_k", TCFG.vad_k); c_.fallback = se.opts.get("fallback", TCFG.fallback); c_.backchannel = se.opts.get("backchannel", TCFG.backchannel); se.tp.c = c_
                    if x.get("instructions"): se.sysp = x["instructions"]
                    td = x["turn_detection"] if "turn_detection" in x else ((x.get("audio") or {}).get("input") or {}).get("turn_detection", "_")
                    if td != "_":   # null / {"type": "none"} = half duplex; {"type": "server_vad" | "semantic_vad"} = the model takes turns (default)
                        man = td is None or (isinstance(td, dict) and str(td.get("type") or "").lower() in ("none", "manual", "client"))
                        if man and not se.manual: se.clear_utt()
                        if not man: se.mbuf = []
                        se.manual = man
                    se.tev = bool(eb.get("thought_events")) or getattr(se, "tev", False)
                    _v = x.get("voice") or eb.get("voice")   # voice_clone 12-08: a cloned voice (clone_<id>) for this session
                    if isinstance(_v, str) and re.fullmatch(r"clone_[a-z0-9]{6,40}|v_[a-z0-9_]{2,60}", _v.strip().lower()): se.voice = _v.strip().lower()   # 12-08: v_* = studio preset character voices (VOICES/<name>.pt|.wav)
                    elif isinstance(_v, str) and _v.strip() in BUILTIN_V: se.bvoice = _v.strip()   # 12-08: a built-in talker voice picked per session (SillyTavern per-character voices)
                    _f = ((x.get("audio") or {}).get("input") or {}).get("format") or {}; _r = x.get("input_audio_sample_rate") or (_f.get("rate") if isinstance(_f, dict) else None)
                    if _r: se.in_rate = int(_r)
                    if x.get("type") == "realtime" or OAI_EVENTS: se.oai = True   # OpenAI Realtime GA client: item ids + audio transcript events
                    _au = x.get("audio") or {}
                    _ic = g711_codec(((_au.get("input") or {}).get("format")) or x.get("input_audio_format"))
                    _oc = g711_codec(((_au.get("output") or {}).get("format")) or x.get("output_audio_format"))
                    if _ic: se.in_codec = _ic; se.in_rate = 8000          # telephony in: G.711 at 8 kHz
                    if _oc: se.out_codec = _oc; se.out_rest = np.zeros(0, np.int16)   # telephony out: 24 kHz pcm16 -> G.711 at 8 kHz
                    tl = eb.get("tools") if eb.get("tools") is not None else x.get("tools")   # harness: client tools (OpenAI Realtime or Chat Completions shape)
                    if tl is not None: se.tools = [t if "function" in t else {"type": "function", "function": {k: v for k, v in t.items() if k != "type"}} for t in tl if isinstance(t, dict)]
                    await se.send(type="session.updated", session={"turn_detection": None if se.manual else {"type": "server_vad"}})
                elif ty == "input_audio_buffer.append":
                    b = base64.b64decode(e["audio"]); fmt = e.get("format", "pcm16")
                    if getattr(se, "in_codec", None) and "format" not in e: x = g711_dec(b, se.in_codec)   # telephony session
                    else: x = np.frombuffer(b, "<f4").copy() if fmt == "pcm_f32le" else np.frombuffer(b, "<i2").astype(np.float32) / 32768
                    sr = int(e.get("sample_rate_hz") or getattr(se, "in_rate", 0) or 16000)
                    if sr != 16000 and len(x): x = np.interp(np.arange(0, len(x), sr / 16000.0), np.arange(len(x)), x).astype(np.float32)   # standby 12-08: clients sending 24 kHz
                    vf = e.get("video_frames") or ([e["image"]] if e.get("image") else [])
                    if vf and img_url(vf[-1]): se.frame = (time.monotonic(), img_url(vf[-1]))   # camera frames ride along with the audio (v1 protocol)
                    await se.feed(x)
                elif ty in ("input_image_buffer.append", "input_image.append", "session.input_image.append"):   # vision 12-08: a picture / camera frame on its own
                    u = img_url(e.get("image") or e.get("image_url") or (e.get("frame") or ""))
                    if u: se.frame = (time.monotonic(), u)
                elif ty == "input_image_buffer.clear": se.frame = None
                elif ty == "input_audio_buffer.commit":
                    if se.manual: ok = se.commit()
                    else:
                        ok = bool(se.in_utt)
                        if ok: await se.release("commit")   # full duplex: the client says the turn is over now
                    if ok: await se.send(type="input_audio_buffer.committed", item_id="item_" + uuid.uuid4().hex[:12])
                    else: await se.send(type="error", error={"type": "invalid_request_error", "code": "input_audio_buffer_commit_empty", "message": "no speech in the audio buffer"})
                elif ty == "input_audio_buffer.clear":
                    se.mbuf = []; se.clear_utt(); await se.send(type="input_audio_buffer.cleared")
                elif ty == "conversation.item.create":
                    it = e.get("item") or {}; role = it.get("role") or "user"; parts = it.get("content") or []; iid = it.get("id") or "item_" + uuid.uuid4().hex[:12]
                    if isinstance(parts, str): parts = [{"type": "input_text", "text": parts}]
                    txt = " ".join(str(q.get("text") or q.get("transcript") or "") for q in parts if isinstance(q, dict) and q.get("type") in ("input_text", "text", "output_text")).strip()
                    try:
                        if role == "user":
                            for q in parts:
                                if not isinstance(q, dict): continue
                                if q.get("type") in ("input_text", "text") and str(q.get("text") or "").strip(): se.parts.append(("text", str(q["text"]).strip()))
                                elif q.get("type") == "input_audio" and q.get("audio"):
                                    x_ = dec_audio(q["audio"], q.get("format") or "pcm16", int(q.get("sample_rate_hz") or getattr(se, "in_rate", 0) or SR))
                                    if len(x_): se.parts.append(("audio", x_))
                        elif role == "system" and txt: se.sysp = txt
                        elif role == "assistant" and txt and se.hist: se.hist[-1]["text"] = (se.hist[-1]["text"] + " " + txt).strip()
                        await se.send(type="conversation.item.created", item={"id": iid, "type": "message", "role": role, "content": [{"type": "input_text", "text": txt}] if txt else []})
                    except Exception as ex: await se.send(type="error", error={"type": "invalid_request_error", "code": "invalid_item", "message": str(ex)[:200]})
                elif ty == "response.create":
                    if se.manual and se.mbuf: se.commit()
                    u = se.user_turn()
                    if u is not None: se.start_now(u, "response.create")
                    elif not se.manual and se.in_utt: await se.release("response.create")
                    else: await se.send(type="error", error={"type": "invalid_request_error", "code": "no_input", "message": "nothing to answer: send audio + input_audio_buffer.commit, or conversation.item.create with input_text, before response.create"})
                elif ty == "tool_result":   # harness: final=false is a progress update, it does not close the call
                    LOG.write(json.dumps(dict(ev="tool_result", call_id=e.get("call_id"), final=e.get("final", True), speak=e.get("speak", True), pending=e.get("call_id") in se.pending, n=len(str(e.get("output", ""))))) + "\n"); LOG.flush()
                    if e.get("final", True) is not False:
                        fut = se.pending.get(e.get("call_id"))
                        if fut is not None and not fut.done():
                            if e.get("speak") is False: se.silent.add(e.get("call_id"))
                            if e.get("say"): se.says[e.get("call_id")] = str(e["say"])[:2000]
                            fut.set_result(str(e.get("output", ""))); own = se.call_owner.pop(e.get("call_id"), None)
                            if TOOL_LATE and own is not None and own.get("gone") == "barge_in" and e.get("speak") is not False:
                                cl = next((c for c in own["calls"] if c["call_id"] == e.get("call_id")), None); se.pending.pop(e.get("call_id"), None)
                                if cl and cl["name"] not in se.opt("silent_tools", ()): asyncio.create_task(se.late(cl, str(e.get("say") or e.get("output") or "")))
                        elif e.get("call_id") in se.open_calls:   # 12-10 TOOLS_ASYNC: a handed-off call's result, whenever it comes
                            o = se.open_calls.pop(e.get("call_id")); txt = str(e.get("say") or e.get("output") or "").strip()[:2000]
                            LOG.write(json.dumps(dict(ev="tool_result_async", call_id=e.get("call_id"), name=o.get("name"), age=round(time.monotonic() - o.get("t", 0), 1), speak=e.get("speak", True), n=len(txt)), ensure_ascii=False) + "\n"); LOG.flush()
                            if txt and e.get("speak") is not False and o.get("name") not in se.opt("silent_tools", ()): asyncio.create_task(se.say(txt))
                        else: await se.send(type="error", error={"type": "invalid_request_error", "code": "unknown_call_id", "message": "no tool call is waiting for call_id %s (one result per call; a later result is not used)" % str(e.get("call_id"))[:60]})
                elif ty in ("session.say", "response.say"):
                    txt = str(e.get("text") or "").strip()[:2000]
                    if txt: asyncio.create_task(se.say(txt)); await se.send(type="session.say.queued", client_event_id=e.get("event_id"))
                elif ty == "session.note":
                    txt = str(e.get("text") or "").strip()[:600]
                    if txt: se.notes.append(txt); se.notes = se.notes[-3:]; await se.send(type="session.note.added", client_event_id=e.get("event_id"))
                elif ty == "response.cancel":
                    saying = bool(se.saying)
                    if saying: se.say_gen += 1   # a say in progress (and the says queued behind it) stops too, as when the user speaks over it
                    if se.reply is not None and "task" in se.reply and not se.reply["task"].done(): se.stop_reply("cancel")
                    elif saying: pass
                    else: await se.send(type="error", error={"type": "invalid_request_error", "code": "response_cancel_not_active", "message": "Cancellation failed: no active response found"})
                elif ty == "session.close": break
                elif ty in BENIGN_EV: pass   # OpenAI Realtime client housekeeping this gateway has no state for
                else: await se.send(type="error", error={"type": "invalid_request_error", "code": "unknown_event", "message": "unsupported event type: %s" % str(ty)[:80]})
            except (asyncio.CancelledError, ConnectionResetError): raise
            except Exception as ex:
                print("realtime event %s failed: %r" % (str(ty)[:40], ex), file=sys.stderr, flush=True)
                try: await se.send(type="error", error={"type": "invalid_request_error", "code": "invalid_event", "message": ("%s: %s" % (str(ty)[:40], repr(ex)))[:200]})
                except Exception: break
    finally:
        se.stop_reply("closed")
        if se.check_task and not se.check_task.done(): se.check_task.cancel()
        if se.bc_task and not se.bc_task.done(): se.bc_task.cancel()
        BC_LOAD.gone(id(se))
    return ws
CJKRE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
def chat_turn(content):
    """OpenAI chat content -> a user turn for UC()"""
    if isinstance(content, str): return {"text": content.strip(), "audio": ""} if content.strip() else None
    au, tx, img = [], [], None
    for q in content or []:
        t = q.get("type")
        if t in ("image_url", "input_image"): img = img_url((q.get("image_url") or {}).get("url") if isinstance(q.get("image_url"), dict) else (q.get("image_url") or q.get("image") or "")); continue
        if t in ("text", "input_text") and str(q.get("text") or "").replace("<|audio|>", "").strip(): tx.append(str(q["text"]).replace("<|audio|>", "").strip())
        elif t == "input_audio": d = q.get("input_audio") or {}; au.append(dec_audio(d.get("data") or "", (d.get("format") or "wav").lower(), int(d.get("sample_rate") or SR)))
        elif t == "audio_url":
            url = (q.get("audio_url") or {}).get("url") or ""
            if not url.startswith("data:"): raise ValueError("audio_url must be a data: URL")
            au.append(dec_audio(url.split(",", 1)[1], "wav"))
    au = [a for a in au if len(a)]; a64 = wav64(np.concatenate(au)) if au else ""
    if not tx and not img: return a64 or None
    if not tx and not a64: return None
    return {"text": "\n".join(tx), "audio": a64, **({"img": img} if img else {})}
def wav24(pcm):
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    return base64.b64encode(bio.getvalue()).decode()
async def text_reply(s, sysp, hist, u, out, st=None):
    """text only: the thinker reasons to the end, then the speaker writes the whole answer (no voice to pace it)"""
    if st is None: st = dict(text="", ntok=0, closed=False, done=False, cut=False, sid="c", emit=None); await thinker(s, hist, u, st)
    msgs = ([{"role": "system", "content": sysp}] if sysp else []) + hist_msgs(hist) + [{"role": "user", "content": UC(u)}, {"role": "assistant", "reasoning": tb(st, 1), "content": ""}]
    body = dict(model=SPK, messages=msgs, temperature=0, max_tokens=int(E("CHAT_MAX_TOKENS", "1024")), stream=True, add_generation_prompt=False, chat_template_kwargs={"enable_thinking": False, "prefill_last": True})
    async with s.post(U, json=body) as resp:
        async for line in resp.content:
            x = line.decode().strip()
            if not x.startswith("data:") or x[5:].strip() == "[DONE]": continue
            j = json.loads(x[5:])
            if "choices" not in j: raise RuntimeError(str(j)[:200])
            for c in j["choices"]:
                d = (c.get("delta") or {}).get("content") or ""
                if d: await out(d)
async def chat_raw(req, f, model):
    """raw chat (raw_body): the thinker's own answer, passed through; only the model name is changed back."""
    s = req.app["s"]; name = json.dumps(LM).encode(); alias = json.dumps(model).encode()
    async with s.post(U, json=f) as r:
        if f.get("stream"):
            resp = web.StreamResponse(status=r.status, headers={"Content-Type": r.headers.get("Content-Type", "text/event-stream"), "Cache-Control": "no-cache"}); await resp.prepare(req)
            async for line in r.content: await resp.write(line.replace(b'"model":' + name, b'"model":' + alias).replace(b'"model": ' + name, b'"model": ' + alias))
            await resp.write_eof(); return resp
        data = await r.read()
        try: j = json.loads(data)
        except ValueError: return web.Response(status=r.status, body=data, content_type="application/json")
        if isinstance(j, dict) and "model" in j: j["model"] = model
        return web.json_response(j, status=r.status)
async def chat(req):
    try:
        body = await req.json()
        f = raw_body(body, LM) if isinstance(body, dict) else None
        if f is not None: return await chat_raw(req, f, body.get("model") or "sophon-v2-executor")
        msgs = body.get("messages") or []; sysp = None; hist = []; cur = []; last_a = None; tcarry = []
        tools = norm_tools(body.get("tools")) if body.get("tools") and body.get("tool_choice") != "none" else []
        for m in msgs:
            role, c = m.get("role"), m.get("content")
            if role == "tool": tcarry.append({"role": "tool", "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)}); continue
            if role == "assistant" and m.get("tool_calls"):   # a call made earlier for the current user turn
                tcarry.append({"role": "assistant", "reasoning": "", "content": "\n".join(call_xml((t.get("function") or {}).get("name"), (t.get("function") or {}).get("arguments")) for t in m["tool_calls"])}); continue
            if role in ("system", "developer"): sysp = c if isinstance(c, str) else " ".join(str(q.get("text") or "") for q in c or [])
            elif role == "user": cur.append(c)
            elif role == "assistant":
                t = c if isinstance(c, str) else " ".join(str(q.get("text") or "") for q in c or []) if c else ((m.get("audio") or {}).get("transcript") or "")
                tcarry = []
                if cur:
                    u_ = [chat_turn(x) for x in cur]; u_ = [x for x in u_ if x]
                    if u_: hist.append({"user": u_[0] if len(u_) == 1 else {"text": "\n".join(x["text"] if isinstance(x, dict) else "" for x in u_).strip(), "audio": next((x if isinstance(x, str) else x.get("audio") for x in u_ if (x if isinstance(x, str) else x.get("audio"))), "")}, "text": (t or "").strip()})
                    cur = []
        us = [x for x in (chat_turn(c) for c in cur) if x]
        if not us: return web.json_response({"error": {"type": "invalid_request_error", "message": "the last message must be a user message with text or audio"}}, status=400)
        u = us[0] if len(us) == 1 else {"text": "\n".join(x["text"] for x in us if isinstance(x, dict) and x.get("text")), "audio": next((x if isinstance(x, str) else x.get("audio") for x in us if (x if isinstance(x, str) else x.get("audio"))), "")}
    except (ValueError, KeyError, TypeError, AttributeError) as ex: return web.json_response({"error": {"type": "invalid_request_error", "message": str(ex)[:300]}}, status=400)
    lang = str(body.get("language") or (body.get("extra_body") or {}).get("language") or ("zh" if CJKRE.search(json.dumps([u.get("text") if isinstance(u, dict) else "", sysp or ""], ensure_ascii=False)) else "en"))[:2]
    lang = lang if lang in ("en", "zh") else "en"; sysp = sysp or (SYS_ZH if lang == "zh" and SYS_ZH else SYS_EN)
    want_audio = "audio" in (body.get("modalities") or ["text", "audio"]); stream = bool(body.get("stream")); model = body.get("model") or "sophon-realtime-v2"
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]; created = int(time.time()); q = asyncio.Queue(); s = req.app["s"]; pre = None
    if tools:   # the thinker decides first: a call goes back to the client, an answer is written from the finished thought
        pre = dict(text="", ntok=0, closed=False, done=False, cut=False, sid="c", emit=None, tools=tools, sysp=sysp if sysp not in (SYS_EN, SYS_ZH) else None, pending={}, open_calls={}, reuse={}, says={}, silent=set(), lang=lang, calls=[], tool_msgs=[], base="", carry=tcarry, return_calls=True)
        await thinker_tools(s, hist, u, pre)
        if pre.get("calls_out"):
            tcs = [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function", "function": {"name": c_["name"], "arguments": json.dumps(c_["arguments"], ensure_ascii=False)}} for c_ in pre["calls_out"]]
            msg = {"role": "assistant", "content": None, "tool_calls": tcs}
            if not stream: return web.json_response({"id": cid, "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}]})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}); await resp.prepare(req)
            ch = lambda d, fin=None: ("data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]}, ensure_ascii=False) + "\n\n").encode()
            await resp.write(ch({"role": "assistant", "content": None, "tool_calls": [dict(t, index=i) for i, t in enumerate(tcs)]})); await resp.write(ch({}, "tool_calls")); await resp.write(b"data: [DONE]\n\n"); await resp.write_eof(); return resp
        pre["done"] = True; pre["closed"] = True
    if want_audio:
        se = Sess(None, req.app); se.lang = lang; se.sysp = sysp; se.hist = hist
        _v = body.get("voice") or (body.get("audio") or {}).get("voice")
        if isinstance(_v, str) and re.fullmatch(r"clone_[a-z0-9]{6,40}|v_[a-z0-9_]{2,60}", _v.strip().lower()): se.voice = _v.strip().lower()
        elif isinstance(_v, str) and _v.strip() in BUILTIN_V: se.bvoice = _v.strip()
        async def snd(**e): await q.put(e)
        se.send = snd; se.pre_st = pre; r_ = se.start_now(u, "chat")
        r_["task"].add_done_callback(lambda t_: q.put_nowait(dict(type="response.done", response={"status": "ended"})))   # a reply that failed before it started still ends the request
    else:
        async def outd(d): await q.put(dict(type="response.output_text.delta", delta=d))
        async def runt():
            try: await text_reply(s, sysp, hist, u, outd, pre); await q.put(dict(type="response.done", response={"status": "completed"}))
            except asyncio.CancelledError: raise
            except Exception as ex: await q.put(dict(type="response.done", response={"status": "failed"}, err=repr(ex)[:200]))
        tt = asyncio.create_task(runt())
    def chunk(delta, modality, fin=None): return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}], "modality": modality}
    text, pcm, status = "", [], "completed"; resp = None
    try:
        if stream:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}); await resp.prepare(req)
            await resp.write(("data: " + json.dumps(chunk({"role": "assistant", "content": ""}, "text"), ensure_ascii=False) + "\n\n").encode())
        while True:
            e = await q.get(); ty = e.get("type")
            if ty == "response.output_text.delta":
                text += e["delta"]
                if stream: await resp.write(("data: " + json.dumps(chunk({"content": e["delta"]}, "text"), ensure_ascii=False) + "\n\n").encode())
            elif ty == "response.output_audio.delta":
                b = base64.b64decode(e["delta"]); pcm.append(b)
                if stream: await resp.write(("data: " + json.dumps(chunk({"audio": {"data": wav24(b)}}, "audio")) + "\n\n").encode())
            elif ty == "response.done":
                status = (e.get("response") or {}).get("status", "completed")
                if status == "ended": status = "completed" if (text or pcm) else "failed"
                break
        if stream:
            await resp.write(("data: " + json.dumps(chunk({}, "text", "stop" if status == "completed" else "error")) + "\n\n").encode()); await resp.write(b"data: [DONE]\n\n"); await resp.write_eof(); return resp
        if status != "completed": return web.json_response({"error": {"type": "server_error", "message": "reply " + status}}, status=500)
        msg = {"role": "assistant", "content": text.strip()}
        if want_audio: msg["audio"] = {"id": "audio_" + cid[9:], "data": wav24(b"".join(pcm)), "format": "wav", "transcript": text.strip(), "expires_at": int(time.time()) + 3600}   # expires_at is required by the OpenAI schema (litellm / the openai SDK reject a message without it)
        return web.json_response({"id": cid, "object": "chat.completion", "created": created, "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]})
    finally:
        if want_audio: se.stop_reply("closed")
        elif not tt.done(): tt.cancel()
async def models(req): return web.json_response({"object": "list", "data": [{"id": "sophon-realtime-v2", "object": "model", "owned_by": "adventists-ai"}] + [{"id": m, "object": "model", "owned_by": "adventists-ai"} for m in sorted(RAW_MODELS)]})
async def mk(app): app["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=aiohttp.TCPConnector(limit=0))
async def health(req): return web.json_response({"ok": True})
app = web.Application(client_max_size=64 * 2**20); app.on_startup.append(mk); app.router.add_get("/v1/realtime", realtime); app.router.add_get("/health", health); app.router.add_post("/v1/chat/completions", chat); app.router.add_get("/v1/models", models)
web.run_app(app, host=E("HOST", "0.0.0.0"), port=int(E("PORT", 8000)), print=None)

"""Feeds recorded speech to the full-duplex engine at real-time speed (20 ms frames) and prints what the Session did.
usage: sim27.py ROOT SCENARIO wav [wav2]     SCENARIO = single | multi | barge | pause"""
import sys, os, time, json, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo/mac"))
from engine import Brain, Session, SR
R, SC = sys.argv[1], sys.argv[2]; W = [sf.read(w, dtype="float32")[0] for w in sys.argv[3:] if w.endswith(".wav")]; LANG = os.environ.get("SIM_LANG", "en")
t = time.time(); B = Brain(R, lang=LANG, sys_prompt=os.environ.get("SIM_SYS"), voice=os.environ.get("SIM_VOICE", "chelsie")); B.warmup(); print("loaded+warm", round(time.time() - t, 1), flush=True)
T0 = time.time(); out = []; stops = []; ECHO = float(os.environ.get("ECHO_DB", "nan")); AEC = os.environ.get("AEC", "1") == "1"; spk = np.zeros(0, np.float32); dl = np.zeros(560, np.float32)   # 35 ms speaker->mic delay
echo = None
if ECHO == ECHO and AEC:
    from aec import Echo
    echo = Echo(35)
REC = os.environ.get("REC"); rec_in = []; rec_out = np.zeros(0, np.float32); rec_t0 = [None]
def play(a):
    global spk, rec_out
    if REC:
        now = int((time.time() - T0) * 24000)
        if a is None: rec_out = rec_out[:now]
        else:
            st = max(now, len(rec_out)); rec_out = np.concatenate([rec_out, np.zeros(st - len(rec_out), np.float32), np.asarray(a, np.float32)])
    if a is None: stops.append(time.time() - T0); spk = np.zeros(0, np.float32)
    else:
        out.append(a); n = int(len(a) * SR / 24000); spk = np.concatenate([spk, np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)])
def log(m):
    e = json.loads(m); e["t"] = round(e["t"] - T0, 2); e.pop("tb", None)
    if e["ev"] in ("turn_check", "reply_start", "first_audio", "reply_done", "barge_in", "merge_abort", "fallback", "error", "resume_start", "accept_later", "turn_check_dropped"): print(json.dumps(e, ensure_ascii=False)[:420], flush=True)
S = Session(B, play, log=log)
def feed(a):
    n0 = time.time()
    if REC:
        if rec_t0[0] is None: rec_t0[0] = n0 - T0
        rec_in.append(np.asarray(a[: len(a) // 320 * 320], np.float32))
    for i in range(0, len(a) - 319, 320):
        if ECHO == ECHO:
            global spk, dl
            far = spk[:320]; spk = spk[320:]; far = np.pad(far, (0, 320 - len(far))); dl = np.concatenate([dl, far]); mic = a[i:i + 320] + (10 ** (ECHO / 20)) * dl[:320]; dl = dl[320:]
            S.feed(echo.process(mic, far) if echo is not None else mic, far=far)
        else: S.feed(a[i:i + 320])
        d = n0 + (i // 320 + 1) * 0.02 - time.time()
        if d > 0: time.sleep(d)
def quiet(sec): feed(np.zeros(int(sec * SR), np.float32))
def until(ev, n=1, max_s=90):
    t = time.time()
    while sum(1 for e in S.events if e["ev"] == ev) < n and time.time() - t < max_s: quiet(0.1)
quiet(0.5)
if SC == "single": feed(W[0]); until("reply_done")
elif SC == "multi":
    feed(W[0]); until("reply_done"); quiet(1.0); feed(W[1]); until("reply_done", 2); quiet(1.0); feed(W[0]); until("reply_done", 3)
elif SC == "barge":
    feed(W[0]); until("first_audio"); quiet(2.5); print("--- user cuts in", round(time.time() - T0, 2), flush=True); feed(W[1]); until("reply_done", 2)
elif SC == "echo":
    feed(W[0]); until("first_audio"); quiet(6.0); print("--- self barge-ins in 6 s of playback:", sum(1 for e in S.events if e["ev"] in ("barge_in", "merge_abort")), flush=True)
    print("--- user cuts in", round(time.time() - T0, 2), flush=True); feed(W[1]); until("reply_done", 2 + sum(1 for e in S.events if e["ev"] == "reply_done" and e.get("cancelled") and False))
elif SC == "bba":
    import random, subprocess, mlx_whisper
    N = int(sys.argv[3]); OUT = sys.argv[4]; f = open(OUT, "a"); DIR = sys.argv[5] if len(sys.argv) > 5 else None
    if DIR: items = [dict(file_name=os.path.join(DIR, x), category="-", official_answer="-") for x in sorted(os.listdir(DIR)) if x.endswith(".wav")]
    else: items = [json.loads(l) for l in open("bba/metadata.jsonl")]; random.Random(5).shuffle(items)
    done = {json.loads(l)["file"] for l in open(OUT)}
    for m in items[:N]:
        if m["file_name"] in done: continue
        w = m["file_name"] if DIR else "bba_wav/" + os.path.basename(m["file_name"])[:-4] + ".wav"
        if not os.path.exists(w): subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", "bba/" + m["file_name"], w], check=True)
        a = sf.read(w, dtype="float32")[0]; S.history.clear(); S.cut = None; S.last_said = ""; e0 = len(S.events); o0 = len(out); t_q = time.time(); feed(a); t_end = time.time(); t = time.time()
        while not any(e["ev"] == "reply_done" and not e["cancelled"] and e["t"] > t_end for e in S.events[e0:]) and time.time() - t < 120: quiet(0.1)
        ev = S.events[e0:]; fa = [e for e in ev if e["ev"] == "first_audio" and e["t"] > t_end]; rd = [e for e in ev if e["ev"] == "reply_done" and not e["cancelled"]]
        y = np.concatenate(out[o0:]) if len(out) > o0 else np.zeros(1, np.float32); n16 = int(len(y) * SR / 24000); y16 = np.interp(np.linspace(0, len(y) - 1, n16), np.arange(len(y)), y).astype(np.float32)
        r = dict(file=m["file_name"], meta=m, audio_in_s=round(len(a) / SR, 1), first_audio_after_speech_s=fa[0]["after_silence_s"] if fa else None, early_starts=sum(1 for e in ev if e["ev"] == "reply_start" and e["t"] <= t_end),
                 early_audio=sum(1 for e in ev if e["ev"] == "first_audio" and e["t"] <= t_end), merge_abort=sum(1 for e in ev if e["ev"] == "merge_abort"), barge=sum(1 for e in ev if e["ev"] == "barge_in"), fallback=sum(1 for e in ev if e["ev"] == "fallback"),
                 reply=rd[-1]["text"] if rd else "", reply_sec=rd[-1]["sec"] if rd else None, speech_s=rd[-1]["audio_s"] if rd else None, t_reply_done_after_speech=round(rd[-1]["t"] - t_end, 2) if rd else None,
                 asr=mlx_whisper.transcribe(y16, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language=LANG)["text"].strip(), info={k: v for k, v in getattr(B, "info", {}).items() if k not in ("reply", "thought")})
        if DIR: os.makedirs(OUT[:-6] + "_wav", exist_ok=True); sf.write(OUT[:-6] + "_wav/" + os.path.basename(w)[:-4] + "_reply.wav", y, 24000)
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); print("Q", r["file"], r["first_audio_after_speech_s"], "early", r["early_starts"], r["early_audio"], "|", r["asr"][-120:], flush=True)
        if rd: quiet(max(0.0, (rd[-1]["audio_s"] or 0) - (rd[-1]["sec"] or 0)) + 0.8)
    W = [np.zeros(SR, np.float32)]
elif SC == "pause":
    h = len(W[0]) // 2; feed(W[0][:h]); quiet(float(os.environ.get("PAUSE", "0.9"))); feed(W[0][h:]); until("reply_done", 1); quiet(3.0)
if SC == "script":   # script: a list of steps  say:FILE | type:TEXT | wait_reply | wait:SECONDS | wait_audio:SECONDS (after the reply's first audio)
    nrd = 0; nfa = 0
    for st in sys.argv[3].split(","):
        k, _, v = st.partition(":")
        if k == "say": feed(sf.read(v, dtype="float32")[0])
        elif k == "type": S.type_text(v); quiet(0.1)
        elif k == "wait_reply":
            nrd = sum(1 for e in S.events if e["ev"] == "reply_done" and not e["cancelled"]) + 1; t = time.time()
            while sum(1 for e in S.events if e["ev"] == "reply_done" and not e["cancelled"]) < nrd and time.time() - t < 90: quiet(0.1)
            r = S.reply
            if r is not None and r.get("t_out"): quiet(max(0.0, r["t_out"] + r["gen_s"] - time.time()) + float(os.environ.get("GAP", "0.7")))
        elif k == "wait_audio":
            n = sum(1 for e in S.events if e["ev"] == "first_audio") + 1; until("first_audio", n); quiet(float(v))
        elif k == "wait": quiet(float(v))
quiet(0.5)
if REC:
    x = np.concatenate(rec_in); n24 = int(len(x) * 1.5); u = np.interp(np.linspace(0, len(x) - 1, n24), np.arange(len(x)), x).astype(np.float32); u = np.concatenate([np.zeros(int(rec_t0[0] * 24000), np.float32), u])
    n = max(len(u), len(rec_out)); u = np.pad(u, (0, n - len(u))); o = np.pad(rec_out, (0, n - len(rec_out)))
    sf.write(REC, np.stack([u, o], 1), 24000); sf.write(REC[:-4] + "_mix.wav", np.clip(u + o, -1, 1), 24000)
    json.dump([{k: v for k, v in e.items() if k != "tb"} | {"t": round(e["t"] - T0, 2)} for e in S.events], open(REC[:-4] + "_events.json", "w"), ensure_ascii=False, indent=0)
print("stops", [round(x, 2) for x in stops], "history", [(h["a_text"] or "")[:120] for h in S.history], "peak_GB", round(__import__("mlx.core").core.get_peak_memory() / 1e9, 1), flush=True)
print("INFO", json.dumps({k: v for k, v in getattr(B, "info", {}).items() if k not in ("thought", "reply")}))

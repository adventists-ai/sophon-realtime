# G0 equivalence: same turn-taking decisions as a reference gateway on synthetic sessions (virtual clock, scripted turn-question answers).
# usage: REF_GATEWAY=/path/ref.py python3 equiv_turn.py old N; python3 equiv_turn.py new N; compare ~/eq/trace_old.json with ~/eq/trace_new.json
# G0 check: the v2/core refactor makes the same turn-taking decisions as v2gw-1.0.1, frame by frame, on synthetic sessions.
import sys, os, asyncio, random, importlib, json, numpy as np, time as _time
FAKE = [1000.0]
_time.monotonic = lambda: FAKE[0]            # one virtual clock for both versions (patched before import)
import aiohttp.web as _w; _w.run_app = lambda *a, **k: None
ENG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"); sys.path.insert(0, ENG)
MODE = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
REF = os.environ.get("REF_GATEWAY", "")   # a frozen copy of the previous gateway.py, e.g. from git show v2gw-1.0.1:v2/gateway/gateway.py
if MODE == "old": sys.path.insert(0, os.path.dirname(REF)); G = importlib.import_module(os.path.basename(REF)[:-3])
else: G = importlib.import_module("gateway")

def session_audio(seed):
    rng = random.Random(seed); x = []; sr = 16000
    bg = rng.choice([0.002, 0.005, 0.01])
    def seg(sec, amp):
        n = int(sec * sr); t = np.arange(n) / sr
        return (amp * np.sin(2 * np.pi * rng.uniform(120, 260) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(2, 6) * t))).astype(np.float32)
    x.append(np.zeros(int(0.5 * sr), np.float32))
    for _ in range(rng.randint(3, 9)):
        kind = rng.random()
        if kind < 0.6: x.append(seg(rng.uniform(0.3, 4.0), rng.uniform(0.05, 0.3)))          # an utterance
        elif kind < 0.8: x.append(seg(rng.uniform(0.08, 0.6), rng.uniform(0.05, 0.2)))       # a short sound ("yeah", noise)
        else: x.append(seg(rng.uniform(0.2, 1.0), rng.uniform(0.015, 0.04)))                 # quiet speech
        x.append(np.zeros(int(rng.choice([0.1, 0.3, 0.6, 1.0, 1.5, 2.2, 3.5]) * sr), np.float32))
    a = np.concatenate(x); return (a + bg * np.random.default_rng(seed).standard_normal(len(a)).astype(np.float32)).astype(np.float32)

async def run_one(seed):
    tr = []; pend = []; rng = random.Random(seed * 7 + 1)
    class WS:
        async def send_str(self, s):
            e = json.loads(s); tr.append(("send", e["type"]))
    async def fake_turn_prob(s, a64, lang, said):
        fut = asyncio.get_event_loop().create_future(); pend.append([FAKE[0] + rng.choice([0.06, 0.12, 0.3]), fut, len(a64)]); return await fut
    async def fake_run_reply(self, r):
        tr.append(("reply_task", r["gen"], len(r["a64"]) if isinstance(r["a64"], str) else -1))
        try:
            await r["ev"].wait(); tr.append(("released", r.get("why_rel"), round(r.get("wait", 0), 3), len(r.get("frames", []))))
            end = FAKE[0] + rng.choice([0.5, 1.5, 4.0])
            while FAKE[0] < end: r["sent"] = FAKE[0] - r["t_rel"]; await asyncio.sleep(0)   # "playing"
            tr.append(("done", r["gen"]))
        except asyncio.CancelledError: tr.append(("cancelled", r.get("why"), bool(r.get("merged")))); raise
        finally:
            if MODE == "old":
                if self.reply is r: self.reply = None
            else: self.tp.reply_done(r)
    G.turn_prob = fake_turn_prob; G.Sess.run_reply = fake_run_reply
    G.LOG = type("L", (), {"write": lambda self, s: tr.append(("log", json.loads(s)["ev"], json.loads(s).get("why"))), "flush": lambda self: None})()
    se = G.Sess(WS(), {"s": None})
    a = session_audio(seed)
    for i in range(0, len(a), 320):
        FAKE[0] += 0.02
        await se.feed(a[i:i + 320])
        for _ in range(3): await asyncio.sleep(0)
        for p in list(pend):
            if p[0] <= FAKE[0] and not p[1].done():
                pf = random.Random(p[2] * 31 + seed).random(); p[1].set_result((pf, 0.0) if MODE == "old" else (pf, 0.0, 0.0)); pend.remove(p)
        for _ in range(5): await asyncio.sleep(0)
    se.stop_reply("closed")
    for _ in range(5): await asyncio.sleep(0)
    return tr

async def main():
    out = {}
    for sd in range(N): FAKE[0] = 1000.0; out[sd] = await run_one(sd)
    json.dump(out, open(os.path.expanduser(f"~/eq/trace_{MODE}.json"), "w"))
    print(MODE, "sessions", N, "events", sum(len(v) for v in out.values()))
loop = asyncio.new_event_loop(); loop.run_until_complete(main()); os._exit(0)

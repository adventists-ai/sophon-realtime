"""Big Bench Audio through the Sophon-Realtime v2 gateway, the way a user talks to it.

Each question is streamed into the realtime websocket in real time (16 kHz, 32 ms frames), followed by
near-silence. The spoken reply (pcm16, 24 kHz) is saved as a wav, and the reply text, the thinking
stream and the timings go to OUT/bba.jsonl. Times are measured from the END of the question audio.

usage:
  python eval/bba_realtime.py --url ws://127.0.0.1:8000/v1/realtime --out runs/bba [--n 1000] [--par 12]
The dataset (ArtificialAnalysis/big_bench_audio, 1000 questions) is downloaded from the Hugging Face Hub
on first use; pass --data DIR to use a local copy (a folder holding metadata.jsonl and data/*.mp3).
The run resumes: questions already in OUT/bba.jsonl are skipped."""
import argparse, asyncio, base64, json, os, random, time, wave
import numpy as np, soundfile as sf, websockets
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
ap.add_argument("--out", default="runs/bba")
ap.add_argument("--data", default=None, help="local dataset folder (metadata.jsonl + data/*.mp3)")
ap.add_argument("--n", type=int, default=1000, help="number of questions (a fixed random subset when < 1000)")
ap.add_argument("--par", type=int, default=12, help="concurrent sessions")
ap.add_argument("--lang", default="en")
ap.add_argument("--timeout", type=float, default=400)
A = ap.parse_args()

if A.data is None:
    from huggingface_hub import snapshot_download
    A.data = snapshot_download("ArtificialAnalysis/big_bench_audio", repo_type="dataset")
os.makedirs(A.out, exist_ok=True); OF = os.path.join(A.out, "bba.jsonl")
done = {json.loads(l)["id"] for l in open(OF)} if os.path.exists(OF) else set()
M = [json.loads(l) for l in open(os.path.join(A.data, "metadata.jsonl"))]
if A.n < len(M): M = sorted(random.Random(5).sample(M, A.n), key=lambda m: m["id"])
M = [m for m in M if f"bba_{m['id']}" not in done]
print("questions to run:", len(M), flush=True)
Q = asyncio.Queue(); [Q.put_nowait(m) for m in M]; LOCK = asyncio.Lock(); CNT = 0
FR = 512  # 32 ms at 16 kHz

async def one(m):
    a, sr = sf.read(os.path.join(A.data, m["file_name"]), dtype="float32"); a = a.mean(1) if a.ndim > 1 else a
    if sr != 16000: a = resample_poly(a, 16000, sr).astype(np.float32)
    a = a + (1e-4 * np.random.default_rng(0).standard_normal(len(a))).astype(np.float32); qlen = len(a) / 16000
    text, thought, audio, ev = "", "", [], []; st = dict(first=None, done=None, nresp=0); sounds = set()
    async with websockets.connect(A.url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {"modalities": ["audio", "text"], "input_audio_format": "pcm_f32le",
                                  "output_audio_format": "pcm16", "extra_body": {"language": A.lang, "thought_events": True}}}))
        t0 = time.monotonic()
        async def rx():
            nonlocal text, thought
            async for msg in ws:
                t = time.monotonic() - t0 - qlen; e = json.loads(msg); ty = e.get("type", "")
                if (e.get("response") or {}).get("metadata", {}).get("backchannel"): sounds.add(e["response"]["id"]); continue
                if e.get("response_id") in sounds: continue      # the listener's sounds ("Mm-hm" at a pause) are not the answer
                if ty == "response.output_audio.delta":
                    if st["first"] is None: st["first"] = round(t, 3)
                    audio.append(base64.b64decode(e["delta"]))
                elif ty == "response.output_text.delta": text += e.get("delta") or ""
                elif ty == "thought.delta": thought += e.get("delta") or ""
                elif ty == "response.created": st["nresp"] += 1; ev.append((round(t, 2), "created"))
                elif ty == "response.done":
                    s = (e.get("response") or {}).get("status"); ev.append((round(t, 2), f"done:{s}"))
                    if s == "completed": st["done"] = round(t, 3)
        rt = asyncio.create_task(rx()); k = 0; total = len(a) + 16000 * 90
        sil = (1e-4 * np.random.default_rng(1).standard_normal(FR)).astype(np.float32)
        while k < total:  # real-time pacing: the question, then up to 90 s of near-silence
            dt = t0 + k / 16000 - time.monotonic()
            if dt > 0: await asyncio.sleep(dt)
            f = a[k:k + FR] if k < len(a) else sil
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(f.tobytes()).decode(), "format": "pcm_f32le", "sample_rate_hz": 16000})); k += FR
            if k > len(a) and st["done"] is not None and time.monotonic() - t0 - qlen > st["done"] + 1.5: break
        rt.cancel()
        try: await ws.send(json.dumps({"type": "session.close"}))
        except Exception: pass
    pcm = b"".join(audio); wf = os.path.join(A.out, f"bba_{m['id']}.wav")
    with wave.open(wf, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    return dict(id=f"bba_{m['id']}", meta={"reference": m["official_answer"], "category": m["category"]}, answer_text=text.strip(), thought=thought.strip(),
                wav=os.path.abspath(wf), qlen=round(qlen, 2), stats=dict(first_audio=st["first"], done=st["done"], speech_sec=round(len(pcm) / 48000, 2),
                nresp=st["nresp"], early=bool(st["first"] is not None and st["first"] < 0), events=ev[:12]))

async def worker():
    global CNT
    while not Q.empty():
        m = await Q.get()
        try: r = await asyncio.wait_for(one(m), A.timeout)
        except Exception as e: r = dict(id=f"bba_{m['id']}", meta={"reference": m["official_answer"], "category": m["category"]}, answer_text="", err=repr(e)[:200])
        async with LOCK:
            with open(OF, "a") as o: o.write(json.dumps(r, ensure_ascii=False) + "\n")
            CNT += 1
            if CNT % 20 == 0: print("done", CNT, time.strftime("%H:%M:%S"), flush=True)

async def main(): await asyncio.gather(*[worker() for _ in range(A.par)]); print("BBA_RUN_DONE", flush=True)
asyncio.run(main())

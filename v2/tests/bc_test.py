# 附和 / 打断测试：python bc_test.py WS LANG Q.wav INJ.wav DELAY OUT.json
import asyncio, json, sys, time, base64
import numpy as np, soundfile as sf, websockets
WS, LANG, QW, IW, DELAY, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
async def main():
    q, _ = sf.read(QW, dtype="float32"); inj, _ = sf.read(IW, dtype="float32")
    ev = []; st = {"first": None, "play_end": 0.0}; t0 = time.monotonic(); T = lambda: time.monotonic() - t0
    async with websockets.connect(WS, max_size=None) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "session.update", "session": {"language": LANG, "extra_body": {"language": LANG}}}))
        async def rx():
            async for m in ws:
                e = json.loads(m); ty = e.get("type", ""); t = T()
                if ty == "response.output_audio.delta":
                    n = len(base64.b64decode(e.get("delta") or "")) / 2 / 24000; s0 = max(t, st["play_end"]); st["play_end"] = s0 + n
                    if st["first"] is None: st["first"] = t
                    continue
                if ty in ("response.output_text.delta", "response.created", "response.done", "input_audio_buffer.speech_started"):
                    ev.append(dict(t=round(t, 2), ty=ty, rid=e.get("response_id") or (e.get("response") or {}).get("id"), d=e.get("delta"), st=(e.get("response") or {}).get("status")))
        rt = asyncio.create_task(rx())
        sent = 0
        async def push(x):
            nonlocal sent
            for i in range(0, len(x), 1600):
                c = x[i:i + 1600]
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(c.astype(np.float32).tobytes()).decode(), "format": "pcm_f32le", "sample_rate_hz": 16000}))
                sent += len(c); d = sent / 16000 - T()
                if d > 0: await asyncio.sleep(d)
        z = lambda s: np.zeros(int(s * 16000), np.float32)
        await push(z(1.0)); await push(q); qend = T()
        while st["first"] is None and T() < qend + 15: await push(z(0.1))
        await push(z(DELAY)); tinj = T(); await push(inj); await push(z(14.0))
        rt.cancel()
    json.dump(dict(qend=round(qend, 2), tinj=round(tinj, 2), ev=ev), open(OUT, "w"), ensure_ascii=False, indent=1)
    # 汇总：每个 response 的文字和状态
    R = {}
    for e in ev:
        if e["rid"] is None: continue
        R.setdefault(e["rid"], {"t": e["t"], "txt": "", "st": None})
        if e["d"]: R[e["rid"]]["txt"] += e["d"]
        if e["st"]: R[e["rid"]]["st"] = e["st"]
    print("qend %.2f inj %.2f" % (qend, tinj))
    for k, v in R.items(): print("  %6.2f %-10s %s" % (v["t"], v["st"], v["txt"][:220].replace("\n", " ")))
asyncio.run(main())

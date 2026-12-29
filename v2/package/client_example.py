"""Minimal client for Sophon-Realtime v2: plays a 16 kHz mono wav to the server in real time and saves what the model says.
usage: python client_example.py question.wav [ws://127.0.0.1:8000/v1/realtime] [reply.wav]     (pip install websockets numpy soundfile)"""
import asyncio, base64, json, sys, time
import numpy as np, soundfile as sf, websockets
WAV = sys.argv[1]; URL = sys.argv[2] if len(sys.argv) > 2 else "ws://127.0.0.1:8000/v1/realtime"; OUT = sys.argv[3] if len(sys.argv) > 3 else "reply.wav"
async def main():
    a, sr = sf.read(WAV, dtype="float32"); a = a.mean(1) if a.ndim > 1 else a
    assert sr == 16000, "please give a 16 kHz wav"
    a = np.concatenate([a, np.zeros(16000 * 30, np.float32)])            # keep sending silence while the model answers
    pcm = (np.clip(a, -1, 1) * 32767).astype("<i2"); out = []; text = ""; t_end = len(pcm) / 16000 - 30; first = None
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {"extra_body": {"language": "en"}}}))
        async def send():
            t0 = time.monotonic()
            for i in range(0, len(pcm), 320):                              # 20 ms frames, real time
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + 320].tobytes()).decode()}))
                await asyncio.sleep(max(0, t0 + (i + 320) / 16000 - time.monotonic()))
        task = asyncio.create_task(send()); t0 = time.monotonic(); done = None; sounds = set()
        while not task.done() and (done is None or time.monotonic() - done < 1.5):
            try: e = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
            except asyncio.TimeoutError: continue
            if (e.get("response") or {}).get("metadata", {}).get("backchannel"): sounds.add(e["response"]["id"]); continue   # "Mm-hm" at a pause: play it, it is not the reply
            if e["type"] == "response.output_audio.delta":
                if first is None and e.get("response_id") not in sounds: first = time.monotonic() - t0 - t_end
                out.append(np.frombuffer(base64.b64decode(e["delta"]), "<i2"))
            elif e["type"] == "response.output_text.delta" and e.get("response_id") not in sounds: text += e["delta"]
            elif e["type"] == "response.done" and (e.get("response") or {}).get("status") == "completed" and time.monotonic() - t0 > t_end: done = time.monotonic()
        task.cancel()
    if out: sf.write(OUT, np.concatenate(out), 24000)
    print("first audio %.2f s after the end of the question" % first if first is not None else "no audio"); print("reply:", text)
asyncio.run(main())

"""Warm-up for Sophon-Realtime v2, run once by serve.sh before it reports ready: the speech model says one sentence, that audio is played to the gateway as a user turn,
and we wait for the spoken reply. After this the first real request is as fast as the following ones.  usage: python warmup.py GATEWAY_PORT TTS_PORT"""
import asyncio, base64, json, sys, time
import aiohttp, numpy as np
GP, TP = sys.argv[1], sys.argv[2]
async def main():
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(f"ws://127.0.0.1:{TP}/v1/audio/speech/stream", max_msg_size=0)
        await ws.send_str(json.dumps({"type": "session.config", "voice": "chelsie", "response_format": "pcm", "split_granularity": "none"}))
        await ws.send_str(json.dumps({"type": "input.text", "text": "Hello, can you hear me? What is two plus three?"})); await ws.send_str(json.dumps({"type": "input.done"})); b = b""
        while True:
            m = await asyncio.wait_for(ws.receive(), 120)
            if m.type == aiohttp.WSMsgType.BINARY: b += m.data
            elif m.type == aiohttp.WSMsgType.TEXT and json.loads(m.data).get("type") in ("session.done", "error"): break
            elif m.type != aiohttp.WSMsgType.TEXT: break
        await ws.close()
        a = np.frombuffer(b, "<i2").astype(np.float32) / 32768
        if len(a) < 2400: print("warm-up: the speech model returned no audio"); return 1
        x = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a)                      # 24 kHz -> 16 kHz
        pcm = (np.clip(np.concatenate([x, np.zeros(16000 * 40)]), -1, 1) * 32767).astype("<i2"); t_end = len(x) / 16000
        g = await s.ws_connect(f"ws://127.0.0.1:{GP}/v1/realtime", max_msg_size=0)
        await g.send_str(json.dumps({"type": "session.update", "session": {"extra_body": {"language": "en"}}}))
        async def send():
            t0 = time.monotonic()
            for i in range(0, len(pcm), 320):
                await g.send_str(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + 320].tobytes()).decode()}))
                await asyncio.sleep(max(0, t0 + (i + 320) / 16000 - time.monotonic()))
        task = asyncio.create_task(send()); t0 = time.monotonic(); ok = False
        while not task.done():
            try: m = await asyncio.wait_for(g.receive(), 1)
            except asyncio.TimeoutError: continue
            if m.type != aiohttp.WSMsgType.TEXT: break
            e = json.loads(m.data)
            if (e.get("response") or {}).get("metadata", {}).get("backchannel"): continue            # a listener's sound, not the reply
            if e["type"] == "response.done" and (e.get("response") or {}).get("status") == "completed" and time.monotonic() - t0 > t_end: ok = True; break
        task.cancel(); await g.close(); print("warm-up", "done" if ok else "did not get a reply", "in %.0f s" % (time.monotonic() - t0)); return 0 if ok else 1
sys.exit(asyncio.run(main()))

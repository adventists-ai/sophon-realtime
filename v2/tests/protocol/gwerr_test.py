import asyncio, json, sys, aiohttp
async def main(port):
    async with aiohttp.ClientSession() as cs:
        ws = await cs.ws_connect(f"ws://127.0.0.1:{port}/v1/realtime")
        out = []
        async def rx():
            async for m in ws: out.append(json.loads(m.data))
        t = asyncio.create_task(rx()); await asyncio.sleep(0.5)
        for raw in ["{not json", "[1,2]", json.dumps({"type": "no.such.event"}), json.dumps({"type": "input_audio_buffer.append", "audio": "!!bad"}),
                    json.dumps({"type": "input_audio_buffer.append"}), json.dumps({"type": "conversation.item.truncate", "item_id": "x"}),
                    json.dumps({"type": "tool_result", "call_id": "call_nope", "output": "x"}), json.dumps({"type": "response.cancel"}), json.dumps({"type": "session.update", "session": {"instructions": "hi"}})]:
            await ws.send_str(raw); await asyncio.sleep(0.3)
        await asyncio.sleep(1); t.cancel()
        print(json.dumps([(e.get("type"), (e.get("error") or {}).get("code")) for e in out]), "closed:", ws.closed)
asyncio.run(main(sys.argv[1]))

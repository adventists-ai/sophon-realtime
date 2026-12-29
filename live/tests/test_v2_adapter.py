"""V2Adapter against a stand-in for the v2 open package gateway (no model): session setup, tools in session.update, tool_call -> event,
tool_result back on the socket, speak=False marker, cancel, set_instructions ack, engine selection. Run: python3 -m pytest -q live/tests"""
import argparse, asyncio, base64, json, os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, websockets
from sophon_live import adapters

TOOL = {"type": "function", "name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}


class FakeV2:
    def __init__(self): self.got = []; self.ws = None

    async def handler(self, ws, *_):
        self.ws = ws
        await ws.send(json.dumps({"type": "session.created", "session": {}}))
        async for raw in ws:
            e = json.loads(raw); self.got.append(e)
            if e["type"] == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": {}}))


class V2AdapterTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake = FakeV2()
        self.srv = await websockets.serve(self.fake.handler, "127.0.0.1", 0)
        port = self.srv.sockets[0].getsockname()[1]
        self.a = adapters.V2Adapter(f"ws://127.0.0.1:{port}/v1/realtime")
        await self.a.start(instructions="be brief", voice="chelsie", lang="en", tools=[TOOL], history=[])
        await asyncio.sleep(0.1)

    async def asyncTearDown(self):
        await self.a.close(); self.srv.close(); await self.srv.wait_closed()

    async def test_tools_go_in_the_session_update(self):
        upd = [e for e in self.fake.got if e["type"] == "session.update"][0]["session"]
        self.assertEqual(upd["tools"], [TOOL]); self.assertEqual(upd["instructions"], "be brief"); self.assertEqual(upd["extra_body"]["language"], "en")
        self.assertIs(upd["extra_body"]["engine"]["backchannel"], False)   # Live has no place for a sound that is not a reply

    async def test_a_tool_call_becomes_an_event_and_its_result_goes_back(self):
        await self.fake.ws.send(json.dumps({"type": "tool_call", "call_id": "c1", "name": "get_weather", "arguments": {"city": "Tokyo"}, "response_id": "r1"}))
        e = await asyncio.wait_for(self.a.q.get(), 2)
        self.assertEqual(e, {"t": "tool_call", "call_id": "c1", "name": "get_weather", "arguments": {"city": "Tokyo"}, "rid": "r1"})
        self.assertTrue(await self.a.tool_result("c1", "Sunny, 20 C"))
        self.assertTrue(await self.a.tool_result("c2", "done", speak=False))
        await asyncio.sleep(0.1)
        res = [e for e in self.fake.got if e["type"] == "tool_result"]
        self.assertEqual({k: res[0][k] for k in ("type", "call_id", "output")}, {"type": "tool_result", "call_id": "c1", "output": "Sunny, 20 C"})   # final / speak ride along for the v2 engine
        self.assertTrue(res[1]["output"].startswith(adapters.V2Adapter.SILENT))

    async def test_string_arguments_are_parsed(self):
        await self.fake.ws.send(json.dumps({"type": "tool_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}))
        e = await asyncio.wait_for(self.a.q.get(), 2)
        self.assertEqual(e["arguments"], {"city": "Oslo"})

    async def test_say_and_note_go_to_the_engine(self):
        # the unified v2 engine (v2/engine) says a text verbatim (session.say) and takes a silent note (session.note); SOPHON_LIVE_V2_SAY=0 turns both off
        self.assertTrue(await self.a.say("hello")); self.assertTrue(await self.a.tool_result(None, "a note")); await asyncio.sleep(0.1)
        self.assertIn({"type": "session.say", "text": "hello"}, self.fake.got); self.assertIn({"type": "session.note", "text": "a note"}, self.fake.got)

    async def test_audio_text_done_and_cancel(self):
        pcm = (np.ones(240) * 1000).astype("<i2").tobytes()
        for ev in ({"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode(), "response_id": "r1"},
                   {"type": "response.output_audio_transcript.delta", "delta": "Hi", "response_id": "r1"},
                   {"type": "response.done", "response": {"id": "r1", "status": "completed"}}):
            await self.fake.ws.send(json.dumps(ev))
        evs = [await asyncio.wait_for(self.a.q.get(), 2) for _ in range(3)]
        self.assertEqual([e["t"] for e in evs], ["audio", "text", "done"]); self.assertEqual(evs[0]["sr"], 24000)
        await self.a.cancel(); await asyncio.sleep(0.1)
        self.assertEqual(self.fake.got[-1], {"type": "response.cancel"})

    async def test_set_instructions_waits_for_the_ack(self):
        ok, err = await self.a.set_instructions("be very brief")
        self.assertTrue(ok); self.assertIsNone(err)
        self.assertEqual(self.fake.got[-1]["session"]["tools"], [TOOL])


class MakeEngineTest(unittest.TestCase):
    def test_engine_type_picks_the_adapter(self):
        ns = lambda t: argparse.Namespace(engine="ws://x/v1/realtime", bridge="http://y", engine_type=t)
        self.assertIsInstance(adapters.make_engine(ns("v2")), adapters.V2Adapter)
        self.assertIsInstance(adapters.make_engine(ns("v1")), adapters.VllmOmniAdapter)

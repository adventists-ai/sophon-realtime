"""OpenAI Realtime (GA) output events in the v2 engine (Sess.send in v2/engine/gateway.py).

A session that sends session.type == "realtime" gets an item_id on its audio deltas and an
audio transcript stream (response.output_audio_transcript.delta / .done) with the same item_id.
Other sessions get exactly the events they got before.
Run: python3 -m unittest v2.tests.test_oai_events   (numpy only; the gateway's other imports are not needed)
"""
import asyncio, base64, json, os, textwrap, types, unittest
import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "engine", "gateway.py")


def _send():
    s = open(SRC, encoding="utf-8").read()
    i = s.index("    async def send(self, **e):")
    j = s.index("\n    def ", i)
    ns = {"np": np, "base64": base64, "json": json}
    exec(textwrap.dedent(s[i:j]), ns)
    return ns["send"]


class WS:
    def __init__(self): self.out = []
    async def send_str(self, x): self.out.append(json.loads(x))


def run(oai, sgl=False):
    se = types.SimpleNamespace(ws=WS())
    if oai: se.oai = True
    if sgl: se.sgl = True
    send = _send()
    pcm = base64.b64encode(np.zeros(240, "<i2").tobytes()).decode()
    async def go():
        await send(se, type="response.created", response={"id": "r1"})
        await send(se, type="response.output_text.delta", response_id="r1", delta="Hello there.")
        await send(se, type="response.output_audio.delta", response_id="r1", delta=pcm)
        await send(se, type="response.output_audio.done", response_id="r1")
        await send(se, type="response.done", response={"id": "r1", "status": "completed"})
    asyncio.run(go())
    return se.ws.out


class OAIEvents(unittest.TestCase):
    def test_realtime_session_gets_item_and_transcript(self):
        out = run(True)
        types_ = [e["type"] for e in out]
        self.assertEqual(types_, ["response.created", "response.output_audio_transcript.delta", "response.output_text.delta",
                                  "response.output_audio.delta", "response.output_audio_transcript.done",
                                  "response.output_audio.done", "response.done"])
        ids = {e.get("item_id") for e in out if e.get("response_id")}
        self.assertEqual(ids, {"item_r1"})
        self.assertEqual(out[1]["delta"], "Hello there.")

    def test_sglang_client_gets_the_text_once(self):
        ty = [e["type"] for e in run(True, True)]
        self.assertIn("response.output_audio_transcript.delta", ty); self.assertNotIn("response.output_text.delta", ty)

    def test_other_sessions_unchanged(self):
        out = run(False)
        self.assertEqual([e["type"] for e in out], ["response.created", "response.output_text.delta", "response.output_audio.delta",
                                                    "response.output_audio.done", "response.done"])
        self.assertTrue(all("item_id" not in e for e in out))


if __name__ == "__main__":
    unittest.main()

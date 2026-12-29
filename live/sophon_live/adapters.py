"""Engine adapters. Every adapter turns one engine session into the same small event stream the gateway understands:

  {"t": "audio", "pcm": np.float32 mono, "sr": int, "rid": str|None}   assistant audio
  {"t": "text", "delta": str, "rid": str|None}                         assistant transcript (spoken text only, no tool calls)
  {"t": "done", "rid": str|None, "status": str}                        a reply finished (completed / cancelled ...)
  {"t": "cancel"}                                                      barge-in: drop audio not yet played
  {"t": "tool_call", "call_id", "name", "arguments", "rid": str|None}  the model called a tool (e.g. delegate); rid: the reply that carried it
  {"t": "call_response_end", "rid": str}                               optional: nothing more is said in reply rid after its call
  {"t": "error", "message": str}

and offers: send_audio(f32 16 kHz), set_instructions(text) -> (ok, error), tool_result(call_id, output, speak), say(text), close()."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import uuid

import aiohttp
import numpy as np
import websockets

log = logging.getLogger("sophon_live.adapter")


def make_engine(args):
    """The engine for one session: the Mac engine in this process (--engine mlx), the Sophon-Realtime v2 open package's own gateway
    (--engine-type v2, or SOPHON_LIVE_ENGINE=v2), or a v1 vLLM-Omni engine behind a socket and the tool bridge (default)."""
    if args.engine == "mlx":
        if os.environ.get("SOPHON_MAC_VERSION", "1") == "2":       # the v2 engine in mac_v2/ (mlx_v2_adapter.py)
            from .mlx_v2_adapter import MlxV2Adapter
            return MlxV2Adapter()
        from .mlx_adapter import MlxAdapter
        return MlxAdapter()
    if (getattr(args, "engine_type", None) or os.environ.get("SOPHON_LIVE_ENGINE", "v1")).strip().lower() == "v2":
        return V2Adapter(args.engine)
    return VllmOmniAdapter(args.engine, args.bridge)


class VllmOmniAdapter:
    """Sophon-Realtime served by vLLM-Omni (/v1/realtime + the plugin's client tool bridge)."""

    def __init__(self, url: str, bridge_url: str):
        self.url, self.bridge_url = url, bridge_url.rstrip("/")
        self.key = "bk_" + uuid.uuid4().hex[:16]
        self.ws = None
        self.q: asyncio.Queue = asyncio.Queue()
        self.cfg: dict = {}
        self._tasks: list = []
        self._http: aiohttp.ClientSession | None = None
        self._closed = False
        self._acks: dict = {}                 # session.update event_id -> future (ok, error)

    async def start(self, *, instructions: str, voice: str, lang: str, tools: list, history: list, tts_lang: str = "", turn_mode: str = "") -> None:
        self.ws = await websockets.connect(self.url, max_size=None, compression=None, open_timeout=15)
        self.cfg = {"modalities": ["audio", "text"], "input_audio_format": "pcm_f32le", "output_audio_format": "pcm16", "voice": voice,
                    "instructions": instructions,
                    "turn_detection": {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500, "min_speech_duration_ms": 250, "prefix_padding_ms": 300},
                    "extra_body": {"auto_response": True, "language": lang, "tts_language": tts_lang or lang, "tools": tools, "tool_mode": "client", "bridge_key": self.key, "history": history}}
        if turn_mode == "client":   # 半双工（2026-11-28）：引擎自己不判轮次（放行 / 兜底都拉到 60 s），只在客户端 commit 时回答；工具结果的续答照常
            self.cfg["extra_body"].update({"min_release_s": 60.0, "min_release_after_s": 0.0, "turn_fallback_s": 60.0})
        await self.ws.send(json.dumps({"type": "session.update", "session": self.cfg}))
        while True:
            e = json.loads(await asyncio.wait_for(self.ws.recv(), 30))
            if e.get("type") == "session.created":
                break
            if e.get("type") == "error":
                raise RuntimeError(f"engine refused the session: {e.get('error')}")
        self._http = aiohttp.ClientSession()
        self._tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._poll()), asyncio.create_task(self._heartbeat())]

    async def _heartbeat(self) -> None:
        """Claude 11-19：引擎会话租约只认心跳 / 模型输出续期（音频 append 不算）。Flash 配置 idle_ttl_s=60，用户一分钟不说话、
        模型也没开口，引擎就发 session.expired 并断开（客户线 11-16/17 共 120 多次"语音服务连接中断"）。每 20 秒发一次心跳。"""
        while not self._closed:
            await asyncio.sleep(20)
            try:
                await self.ws.send(json.dumps({"type": "session.heartbeat"}))
            except Exception:  # noqa: BLE001
                return

    async def send_audio(self, f32: np.ndarray, frame: str | None = None) -> None:
        if self.ws is None or self._closed:
            return
        ev = {"type": "input_audio_buffer.append", "audio": base64.b64encode(f32.astype("<f4").tobytes()).decode(), "format": "pcm_f32le", "sample_rate_hz": 16000}
        if frame:
            ev["video_frames"] = [frame]          # camera (studio Live): the engine keeps the newest frame for a few seconds
        await self.ws.send(json.dumps(ev))

    async def commit(self) -> None:
        """半双工：这一轮说完了，马上回答。"""
        if self.ws is not None and not self._closed:
            await self.ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

    async def clear_input(self) -> None:
        if self.ws is not None and not self._closed:
            await self.ws.send(json.dumps({"type": "input_audio_buffer.clear"}))

    async def cancel(self) -> None:
        if self.ws is not None and not self._closed:
            await self.ws.send(json.dumps({"type": "response.cancel"}))

    async def set_instructions(self, text: str) -> tuple[bool, dict | None]:
        """Change instructions / tools mid-call. Sends only what may change (never the voice: the engine refuses any voice in
        session.update once audio has started) and waits for the engine's answer: (True, None) or (False, error)."""
        self.cfg["instructions"] = text
        eid = "evt_" + uuid.uuid4().hex[:16]
        fut = asyncio.get_running_loop().create_future(); self._acks[eid] = fut
        try:
            await self.ws.send(json.dumps({"type": "session.update", "event_id": eid,
                                           "session": {"instructions": text, "extra_body": self.cfg["extra_body"]}}))
            return await asyncio.wait_for(fut, 15)
        except asyncio.TimeoutError:
            return False, {"code": "engine_timeout", "message": "the engine did not confirm session.update within 15 s"}
        finally:
            self._acks.pop(eid, None)

    async def say(self, text: str) -> bool:
        """Speak this text verbatim in the session voice as the next reply (it is kept in the conversation history)."""
        try:
            async with self._http.post(f"{self.bridge_url}/bridge/{self.key}/say", json={"text": text}, timeout=aiohttp.ClientTimeout(total=10)) as r:
                return r.status == 200
        except Exception as e:  # noqa: BLE001
            log.warning("say failed: %s", e)
            return False

    async def say(self, text: str) -> bool:
        """原样用会话音色念一段话（写进对话历史）：引擎插件的 /bridge/<key>/say。用户正在说话 / 上一条还没播完时由引擎排队。"""
        try:
            async with self._http.post(f"{self.bridge_url}/bridge/{self.key}/say", json={"text": text},
                                       timeout=aiohttp.ClientTimeout(total=10)) as r:
                return r.status == 200
        except Exception as e:  # noqa: BLE001
            log.warning("say failed: %s", e)
            return False

    async def tool_result(self, call_id: str | None, output: str, speak: bool = True, final: bool = True, say: str | None = None) -> bool:
        try:
            async with self._http.post(f"{self.bridge_url}/bridge/{self.key}/result", json={"call_id": call_id, "output": output, "speak": speak},
                                       timeout=aiohttp.ClientTimeout(total=10)) as r:
                return r.status == 200
        except Exception as e:  # noqa: BLE001
            log.warning("tool_result failed: %s", e)
            return False

    async def _recv(self) -> None:
        try:
            async for raw in self.ws:
                e = json.loads(raw); t = e.get("type", "")
                rid = e.get("response_id") or (e.get("response") or {}).get("id")
                if t == "response.output_audio.delta":
                    b = base64.b64decode(e.get("delta") or "")
                    if b:
                        pcm = np.frombuffer(b, "<i2").astype(np.float32) / 32768.0
                        await self.q.put({"t": "audio", "pcm": pcm, "sr": int(e.get("sample_rate_hz") or 24000), "rid": rid})
                elif t in ("response.output_audio_transcript.delta", "response.output_text.delta", "response.text.delta"):
                    if e.get("delta"):
                        await self.q.put({"t": "text", "delta": e["delta"], "rid": rid})
                elif t == "response.done":
                    await self.q.put({"t": "done", "rid": rid, "status": (e.get("response") or {}).get("status", "completed")})
                elif t == "audio.cancelled":
                    await self.q.put({"t": "cancel"})
                elif t == "session.updated":
                    fut = next((f for f in self._acks.values() if not f.done()), None)
                    if fut is not None: fut.set_result((True, None))
                elif t == "error":
                    err = e.get("error") or {}
                    fut = self._acks.get(err.get("event_id") or e.get("event_id"))
                    if fut is not None and not fut.done():
                        fut.set_result((False, err)); continue
                    await self.q.put({"t": "error", "message": json.dumps(e.get("error"), ensure_ascii=False)[:300]})
        except websockets.ConnectionClosed:
            pass
        finally:
            if not self._closed:
                await self.q.put({"t": "error", "message": "engine connection closed"})

    async def _poll(self) -> None:
        while not self._closed:
            try:
                async with self._http.get(f"{self.bridge_url}/bridge/{self.key}/events?wait=20", timeout=aiohttp.ClientTimeout(total=30)) as r:
                    j = await r.json()
                for ev in j.get("events", []):
                    if ev.get("type") == "tool_call":
                        await self.q.put({"t": "tool_call", "call_id": ev.get("call_id"), "name": ev.get("name"), "arguments": ev.get("arguments") or {}})
            except asyncio.CancelledError:
                return
            except Exception as e:  # noqa: BLE001
                if not self._closed:
                    log.warning("bridge poll: %s", e); await asyncio.sleep(1)

    async def close(self) -> None:
        self._closed = True
        for t in self._tasks:
            t.cancel()
        try:
            if self.ws is not None:
                await self.ws.close()
        except Exception:  # noqa: BLE001
            pass
        if self._http is not None:
            await self._http.close()


class V2Adapter:
    """Sophon-Realtime v2 (29B) served by its tool gateway (v2gw_t5, OpenAI-Realtime style /v1/realtime).

    Same small event stream as VllmOmniAdapter. Differences (12-08, gateway-1.0.0-rc6):
    - tool calls arrive on the same websocket ({"type": "tool_call"}), results go back as {"type": "tool_result"}; no HTTP bridge;
    - the v2 gateway does its own turn-taking: commit / clear / cancel are no-ops, so v2 is full-duplex only (no half-duplex);
    - no verbatim say (SPEAK -> "unsupported"); a note without a pending call is not accepted;
    - speak=False results are sent with a "do not mention" marker (the v2 thinker reads it and stays silent about it).
    Selected with SOPHON_LIVE_ENGINE=v2.

    12-09 (gateway-1.0.0-rc7, v2 harness backend v2h.py): with the v2h backend
    - say -> {"type": "session.say"} (verbatim in the session voice, device SPEAK / tool cues);
    - a note (tool_result without call_id) -> {"type": "session.note"};
    - results carry final (a progress update is final=false and does not close the call); a call left with only
      progress updates is closed with the last one after V2_FINAL_IDLE_S (SOPHON_LIVE_V2_FINAL_IDLE_S, default 25 s);
    - camera frames ride along with the audio (video_frames), as with the v1 engines;
    - a final handoff result carries say (the 【说】 text): v2h says it verbatim (the persona must not reword the back office's script).
    v2gw_t5 (the 12-06 tool gateway) ignores session.say / session.note / final; SOPHON_LIVE_V2_SAY=0 keeps the old "unsupported".
    """

    SILENT = "（后台已处理，不需要再提这件事，也不要说出这段话。）"

    def __init__(self, url: str, bridge_url: str = ""):
        self.url = url; self.bridge_url = bridge_url
        self.ws = None; self.q: asyncio.Queue = asyncio.Queue(); self.cfg: dict = {}; self._tasks: list = []; self._closed = False
        self.key = uuid.uuid4().hex[:12]; self._http = None
        self._open: dict = {}   # call_id -> (last progress output, promote timer)
        self.final_idle = float(os.environ.get("SOPHON_LIVE_V2_FINAL_IDLE_S", "25"))
        self.can_say = os.environ.get("SOPHON_LIVE_V2_SAY", "1") != "0"
        self._ack = None   # session.updated wait (set_instructions)

    async def start(self, *, instructions: str, voice: str, lang: str, tools: list, history: list, tts_lang: str = "", turn_mode: str = "") -> None:
        self.ws = await websockets.connect(self.url, max_size=None, compression=None, open_timeout=15)
        self.cfg = {"instructions": instructions, "voice": voice, "tools": tools or [], "extra_body": {"language": lang}}   # session.tools: read by the v2 engine and the open-package gateway alike
        self.cfg["extra_body"]["engine"] = {"backchannel": False}   # the listener's sounds are responses of their own; the Live protocol would show each as a reply and cut the user's transcript there
        while True:
            e = json.loads(await asyncio.wait_for(self.ws.recv(), 30))
            if e.get("type") == "session.created":
                break
            if e.get("type") == "error":
                raise RuntimeError(f"engine refused the session: {e.get('error')}")
        await self.ws.send(json.dumps({"type": "session.update", "session": self.cfg}))
        self._tasks = [asyncio.create_task(self._recv())]

    async def send_audio(self, f32: np.ndarray, frame: str | None = None) -> None:
        if self.ws is None or self._closed:
            return
        ev = {"type": "input_audio_buffer.append", "audio": base64.b64encode(f32.astype("<f4").tobytes()).decode(), "format": "pcm_f32le", "sample_rate_hz": 16000}
        if frame:
            ev["video_frames"] = [frame]
        await self.ws.send(json.dumps(ev))

    async def commit(self) -> None: return None
    async def clear_input(self) -> None: return None
    async def cancel(self) -> None:
        if self.ws is not None and not self._closed:   # (open package 12-11) the v2 engine really stops the reply
            try: await self.ws.send(json.dumps({"type": "response.cancel"}))
            except Exception as e: log.warning("cancel failed: %s", e)  # noqa: BLE001

    async def set_instructions(self, text: str):
        """Change instructions mid-call; waits up to 15 s for session.updated (as the v1 adapter)."""
        self.cfg["instructions"] = text
        if self.ws is None or self._closed:
            return False, {"code": "engine_closed", "message": "the engine session is closed"}
        self._ack = asyncio.get_running_loop().create_future()
        try:
            await self.ws.send(json.dumps({"type": "session.update", "session": self.cfg}))
            return await asyncio.wait_for(self._ack, 15)
        except asyncio.TimeoutError:
            return False, {"code": "engine_timeout", "message": "the engine did not confirm session.update within 15 s"}
        finally:
            self._ack = None

    async def say(self, text: str) -> bool:
        if not self.can_say or not text or self.ws is None or self._closed:
            return False
        try:
            await self.ws.send(json.dumps({"type": "session.say", "text": text})); return True
        except Exception as e:  # noqa: BLE001
            log.warning("say failed: %s", e); return False

    async def tool_result(self, call_id, output: str, speak: bool = True, final: bool = True, say: str | None = None) -> bool:
        if self.ws is None or self._closed:
            return False
        if not call_id:   # a note: a silent hint for the model's next replies
            if not self.can_say or not output:
                return False
            try:
                await self.ws.send(json.dumps({"type": "session.note", "text": output})); return True
            except Exception as e:  # noqa: BLE001
                log.warning("note failed: %s", e); return False
        old = self._open.pop(call_id, None)
        if old is not None and old[1] is not None:
            old[1].cancel()
        if not final:
            tm = asyncio.get_running_loop().call_later(self.final_idle, lambda: asyncio.ensure_future(self._promote(call_id)))
            self._open[call_id] = (output, tm, speak)
        try:
            ev = {"type": "tool_result", "call_id": call_id, "final": bool(final), "speak": bool(speak), "output": output if speak else f"{self.SILENT}{output}"}
            if say and speak and final:
                ev["say"] = say       # the back office's own words for the user (handoff 【说】): v2h says them verbatim
            await self.ws.send(json.dumps(ev, ensure_ascii=False))
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("tool_result failed: %s", e); return False

    async def _promote(self, call_id) -> None:
        """only progress updates came for this call and then nothing for V2_FINAL_IDLE_S: the last one is the result"""
        x = self._open.pop(call_id, None)
        if x is not None:
            log.info("v2: call %s closed with its last update after %.0f s without a final result", call_id, self.final_idle)
            await self.tool_result(call_id, x[0], speak=x[2], final=True)

    async def _recv(self) -> None:
        try:
            async for raw in self.ws:
                e = json.loads(raw); t = e.get("type", "")
                rid = e.get("response_id") or (e.get("response") or {}).get("id")
                if t == "response.output_audio.delta":
                    b = base64.b64decode(e.get("delta") or "")
                    if b:
                        await self.q.put({"t": "audio", "pcm": np.frombuffer(b, "<i2").astype(np.float32) / 32768.0, "sr": int(e.get("sample_rate_hz") or 24000), "rid": rid})
                elif t in ("response.output_audio_transcript.delta", "response.output_text.delta", "response.text.delta"):
                    if e.get("delta"):
                        await self.q.put({"t": "text", "delta": e["delta"], "rid": rid})
                elif t == "response.done":
                    st = (e.get("response") or {}).get("status", "completed")
                    if st == "cancelled":   # (open package 12-11) barge-in or response.cancel in the engine: drop that reply's audio not yet played
                        await self.q.put({"t": "cancel", "rid": rid})
                    await self.q.put({"t": "done", "rid": rid, "status": st})
                elif t == "audio.cancelled":
                    await self.q.put({"t": "cancel"})
                elif t == "tool_call":
                    args = e.get("arguments")
                    if isinstance(args, str):
                        try: args = json.loads(args)
                        except ValueError: args = {"raw": args}
                    await self.q.put({"t": "tool_call", "call_id": e.get("call_id"), "name": e.get("name"), "arguments": args or {}, "rid": rid})
                elif t == "session.updated":
                    if self._ack is not None and not self._ack.done(): self._ack.set_result((True, None))
                elif t == "error":
                    if self._ack is not None and not self._ack.done():
                        self._ack.set_result((False, e.get("error") or {})); continue
                    await self.q.put({"t": "error", "message": json.dumps(e.get("error"), ensure_ascii=False)[:300]})
        except websockets.ConnectionClosed:
            pass
        finally:
            if not self._closed:
                await self.q.put({"t": "error", "message": "engine connection closed"})

    async def close(self) -> None:
        self._closed = True
        for t in self._tasks:
            t.cancel()
        for x in self._open.values():
            if x[1] is not None:
                x[1].cancel()
        self._open.clear()
        try:
            if self.ws is not None:
                await self.ws.close()
        except Exception:  # noqa: BLE001
            pass


def make_adapter(url: str, bridge_url: str):
    """SOPHON_LIVE_ENGINE=v2 -> Sophon-Realtime v2 (29B); otherwise the v1 vLLM-Omni engines (Tag / Flash / E2E)."""
    if os.environ.get("SOPHON_LIVE_ENGINE", "").strip().lower() == "v2":
        return V2Adapter(url, bridge_url)
    return VllmOmniAdapter(url, bridge_url)

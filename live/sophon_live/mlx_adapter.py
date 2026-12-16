"""The Mac engine (mac/engine.py, MLX) as a gateway engine, and an MLX transcript model.

MlxAdapter has the same methods and event stream as VllmOmniAdapter (see adapters.py), but the model runs in this process instead of behind a /v1/realtime socket and the tool bridge: tool calls come from Session's on_tool_call and go back through Session.tool_result. The model is loaded once per process (MlxEngine.load) and holds one conversation at a time. Not carried over from the CUDA engine: the voice and the language are those the model was loaded with, and a history passed at the start is ignored (the Mac engine's history is audio).

MlxASR is the gateway's transcript model on MLX (Qwen3-ASR through mlx-audio) in place of the transformers one, which is hard-coded to CUDA."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import sys
import threading
import uuid

import numpy as np

log = logging.getLogger("sophon_live.mlx")
FR = 320                                     # the Mac engine takes 20 ms frames at 16 kHz
MLX_ASR_DEFAULT = "mlx-community/Qwen3-ASR-0.6B-8bit"
# how long a tool call may take before the engine answers it with an error itself; an agent consult can take half a minute
TOOL_TIMEOUT_S = float(os.environ.get("SOPHON_LIVE_TOOL_TIMEOUT", "120"))
CLOSE_WAIT_S = 15.0                            # close() waits this long for the conversation's worker to stop


def _slot_wait_s() -> float:
    """How long start() waits for the previous conversation to give the model back: SOPHON_LIVE_SLOT_WAIT_S, default 20 s, longer
    than the 15 s MlxAdapter.close() gives the worker to stop. Read at each start, so a change needs no restart."""
    try:
        return float(os.environ.get("SOPHON_LIVE_SLOT_WAIT_S", "20"))
    except ValueError:
        log.warning("SOPHON_LIVE_SLOT_WAIT_S is not a number: waiting 20 s")
        return 20.0


class MlxEngine:
    """The model, loaded once, and the one conversation it can hold."""
    brain = None
    lang = None
    busy = False
    free = threading.Event()                    # set whenever a conversation gives the model back

    @classmethod
    def load(cls, root: str, lang: str, voice: str) -> None:
        mac = os.environ.get("SOPHON_MAC_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mac")
        if mac not in sys.path:
            sys.path.insert(0, mac)
        from engine import Brain, raise_qos
        raise_qos()                              # the gateway's own thread, which paces the audio
        cls.brain = Brain(root, lang=lang, voice=voice, sys_prompt=os.path.join(mac, "system_prompt.json"))
        cls.brain.warmup()
        cls.lang = lang


class MlxAdapter:
    """One conversation on the Mac engine, as the gateway's engine."""

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()
        self.cfg: dict = {"extra_body": {}}
        self.sess = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._rid: str | None = None
        self._buf = np.zeros(0, np.float32)
        self._closed = False
        self._owns = False

    async def start(self, *, instructions: str, voice: str, lang: str, tools: list, history: list, tts_lang: str = "",
                    turn_mode: str = "") -> None:
        """tts_lang and turn_mode come from the GPT-Live face, which gives every engine the same arguments. The Mac engine speaks the
        language it was loaded with and takes turns itself: another tts_lang, or turn_mode "client", is logged and not applied."""
        if MlxEngine.brain is None:
            raise RuntimeError("the Mac engine is not loaded")
        if MlxEngine.busy:
            # a reconnect right after a close: the previous conversation's worker may still be finishing its last job, so wait
            # (bounded) for it to give the model back instead of refusing the new session at once
            wait_s = _slot_wait_s()
            log.info("mac engine: waiting up to %.1f s for the previous conversation to give the model back", wait_s)
            MlxEngine.free.clear()
            await asyncio.to_thread(MlxEngine.free.wait, wait_s)
        if self._closed:                          # the session was closed while it waited: it must not take the model
            raise RuntimeError("the session closed while waiting for the Mac engine")
        if MlxEngine.busy:
            raise RuntimeError("the Mac engine holds one conversation at a time")
        MlxEngine.busy = self._owns = True
        if lang != MlxEngine.lang:
            log.warning("the model was loaded for %r and the session asks for %r: keeping %r", MlxEngine.lang, lang, MlxEngine.lang)
        if history:
            log.warning("the Mac engine does not carry a text history over (%d messages ignored)", len(history))
        self._note_live_args(lang, tts_lang, turn_mode)
        from engine import Session
        self.loop = asyncio.get_running_loop()
        self.cfg["extra_body"] = {"tools": tools, "language": lang, "history": history}
        MlxEngine.brain.set_instructions(instructions)
        self.sess = Session(MlxEngine.brain, self._play, log=self._log, tools=tools, on_tool_call=self._on_tool_call, on_text=self._on_text,
                            tool_timeout=TOOL_TIMEOUT_S)

    # ----------------------------------------------------------------------------------------------------------------------- engine to gateway
    def _put(self, item: dict) -> None:
        if self.loop is not None and not self._closed:
            self.loop.call_soon_threadsafe(self.q.put_nowait, item)

    def _rid_now(self) -> str:
        if self._rid is None:
            self._rid = "resp_" + uuid.uuid4().hex[:16]
        return self._rid

    def _play(self, x) -> None:                 # the engine's worker thread: 24 kHz reply audio, or None when the user cut in
        if x is None:
            self._put({"t": "cancel"})
        else:
            self._spoke_rid = self._rid_now()      # this reply has sound: it is not a call-only response
            self._put({"t": "audio", "pcm": np.asarray(x, np.float32), "sr": 24000, "rid": self._spoke_rid})

    def _log(self, m: str) -> None:
        e = json.loads(m)
        if e.get("ev") == "reply_start":
            self._rid = "resp_" + uuid.uuid4().hex[:16]
        elif e.get("ev") == "reply_done":
            rid, self._rid = self._rid_now(), None
            self._put({"t": "done", "rid": rid, "status": "cancelled" if e.get("cancelled") else "completed"})
        elif e.get("ev") == "error":
            self._put({"t": "error", "message": f"{e.get('where')}: {e.get('err')}"})

    def _on_text(self, delta: str) -> None:      # the spoken text as it is written, ahead of the audio (the gateway releases it as the audio plays)
        self._put({"t": "text", "delta": delta, "rid": self._rid_now()})

    def _on_tool_call(self, call: dict) -> None:   # the engine's worker thread, as the call is emitted
        rid = self._rid_now()                     # the reply that carried the call, so the gateway can match its end
        self._put({"t": "tool_call", "call_id": call["id"], "name": call["name"], "arguments": call["arguments"], "rid": rid})
        if self._call_first() and getattr(self, "_spoke_rid", None) != rid:   # only a call-only reply is ended early
            # call-first: the engine decided before speaking and now waits for the tool result; its answer comes as a new reply, so
            # nothing more is said in this one and the gateway ends the call's response now instead of after its 1.5 s wait
            self._put({"t": "call_response_end", "rid": rid})

    def _call_first(self) -> bool:
        """True when the engine speaks only after a call's result (call-first). False in the lead-in style, which may speak after the
        call: no call_response_end then, and the gateway keeps its 1.5 s wait. SOPHON_LIVE_CALL_END=1 / 0 forces it; otherwise it
        follows SOPHON_TOOL_STYLE as mac/tools.py does ("first", the default, is call-first; "leadin" is not)."""
        v = os.environ.get("SOPHON_LIVE_CALL_END", "")
        if v in ("0", "1"):
            return v == "1"
        # mac/tools.py picks the call wording from SOPHON_TOOL_STYLE: "first" (default) calls before any words, "leadin" may speak first
        return os.environ.get("SOPHON_TOOL_STYLE", "first") != "leadin"

    # ----------------------------------------------------------------------------------------------------------------------- gateway to engine
    @staticmethod
    def _note_live_args(lang: str, tts_lang: str, turn_mode: str) -> None:
        """What the GPT-Live face asks of every engine and the Mac engine does not do: say so at the session's start, then go on."""
        if tts_lang and tts_lang != lang:
            log.warning("the Mac engine has no separate speech language; %r is not applied", tts_lang)
        if turn_mode:
            log.warning("the Mac engine takes turns itself; turn mode %r is not applied (commit and clear do nothing)", turn_mode)

    async def send_audio(self, f32: np.ndarray, frame: str | None = None) -> None:
        """frame is a camera picture the GPT-Live face may send with the audio; the Mac engine takes audio only, so it is not used."""
        if self.sess is None or self._closed:
            return
        self._buf = np.concatenate([self._buf, np.asarray(f32, np.float32)])
        while len(self._buf) >= FR:
            f, self._buf = self._buf[:FR], self._buf[FR:]
            self.sess.feed(f)

    async def set_instructions(self, text: str):
        """(ok, error) like VllmOmniAdapter.set_instructions. The change is queued on the model thread, after the job in progress, so a
        reply being written never sees half of it; it is not awaited, so client audio keeps flowing meanwhile."""
        b, tools = MlxEngine.brain, self.cfg["extra_body"].get("tools")

        def apply():
            b.set_instructions(text); b.set_tools(tools)
        b.submit(apply)
        return True, None

    async def say(self, text: str) -> bool:
        """Speaking a given text verbatim is not available on the Mac engine: the gateway answers response.create(say) with an error."""
        return False

    async def cancel(self) -> bool:
        """A client's response.cancel: stop the reply in progress as a barge-in would; what was heard stays in the history."""
        return bool(self.sess is not None and self.sess.interrupt())

    async def commit(self) -> None:
        """A client's end of turn (the GPT-Live face's client turn mode): the Mac engine takes turns itself, so nothing to do."""
        return None

    async def clear_input(self) -> None:
        """A client's request to drop the audio of this turn: not available on the Mac engine, which has already heard it."""
        return None

    async def tool_result(self, call_id: str | None, output: str, speak: bool = True, final: bool = True, say: str | None = None) -> bool:
        """final and say are the GPT-Live face's (a progress update, a text to say as it is): every result goes to the engine as
        before, as with the v1 engine adapter."""
        return bool(self.sess is not None and self.sess.tool_result(call_id, output, speak=speak))

    async def close(self) -> None:
        self._closed = True
        if self.sess is not None:
            self.sess.close()
            stopped = await asyncio.to_thread(self.sess.stopped.wait, CLOSE_WAIT_S)   # the model is shared: the next conversation waits for this worker
            if not stopped:
                log.warning("mac engine: the conversation's worker has not stopped after %.0f s; releasing the slot anyway", CLOSE_WAIT_S)
        if self._owns:
            MlxEngine.busy = False
            MlxEngine.free.set()
            log.info("mac engine: conversation slot released")


class MlxASR:
    """Input transcript on MLX: Qwen3-ASR through mlx-audio. A callable from 16 kHz float32 audio to text, like the gateway's ASR."""

    def __init__(self, model_id: str = MLX_ASR_DEFAULT):
        # MLX streams are thread-local and the gateway calls the model from worker threads (asyncio.to_thread): load and run it on one thread
        self._ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sophon-asr")

        def load():
            from mlx_audio.stt import load as stt_load
            return stt_load(model_id)
        self.model = self._ex.submit(load).result()

    def _run(self, a16k: np.ndarray) -> str:
        r = self.model.generate(np.asarray(a16k, np.float32))
        return (getattr(r, "text", r) or "").strip()

    def __call__(self, a16k: np.ndarray) -> str:
        return self._ex.submit(self._run, a16k).result()

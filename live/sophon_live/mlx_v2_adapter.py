"""The v2 Mac engine (Sophon-Realtime-v2 MLX, mac_v2/engine.py) as a gateway engine, for plain conversation.

MlxV2Adapter has the same methods and event stream as MlxAdapter (mlx_adapter.py), which it subclasses: only what differs on
v2 is here, and mlx_adapter.py is unchanged. The model is loaded once per process (load_v2) into the same one-conversation
slot (MlxEngine). Select it with SOPHON_MAC_VERSION=2. The engine comes from this repository's mac_v2/; SOPHON_MAC_V2_DIR
names another folder with a v2 engine.py instead (it needs the same settle() and stop job as mac_v2/).

Not available on v2 yet:
- function calling: declared tools are ignored, with a warning, and no call is ever made;
- session instructions: the model keeps the system prompt it was loaded with (system_<lang>.txt in the model folder, else
  mac_v2/system_en.txt);
- text while a reply is spoken: the reply's text is sent once, when it has been generated, and not for a cut reply.
Carried over from MlxAdapter: the voice and the language are those the model was loaded with, and a history passed at the
start is ignored."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time

from sophon_live.mlx_adapter import MlxAdapter, MlxEngine, _slot_wait_s

log = logging.getLogger("sophon_live.mlx")
OUT_SR = 24000                               # the gateway's output rate; the v2 Session also counts in 24 kHz samples


def mac_v2_dir() -> str:
    """The folder the v2 engine is imported from: SOPHON_MAC_V2_DIR when set, else this repository's mac_v2/."""
    d = os.environ.get("SOPHON_MAC_V2_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mac_v2")
    return os.path.realpath(d)


def load_v2(root: str, lang: str, voice: str) -> None:
    """Load the v2 model into the shared slot, once per process, in place of MlxEngine.load. Refuses to start, with a message
    that says why, when the folder has no engine.py, when another engine module is already imported, or when the v2 engine
    lacks the two changes this adapter needs (settle() after each worker job, and a worker that ends on a stop job), as an older
    copy such as the Hugging Face package's own engine.py does."""
    mac = mac_v2_dir()
    if not os.path.isfile(os.path.join(mac, "engine.py")):
        if os.environ.get("SOPHON_MAC_V2_DIR"):
            raise RuntimeError(f"no v2 engine.py in {mac} (SOPHON_MAC_V2_DIR names it): unset SOPHON_MAC_V2_DIR to use mac_v2/ from this checkout")
        raise RuntimeError(f"no v2 engine.py in {mac}: this checkout has no mac_v2/; update it to current main")
    if mac not in sys.path:
        sys.path.insert(0, mac)
    import engine
    if os.path.dirname(os.path.realpath(getattr(engine, "__file__", "") or "")) != mac:
        raise RuntimeError(f"'engine' was already imported from {getattr(engine, '__file__', '?')}, not from {mac}")
    if not hasattr(engine, "settle"):
        raise RuntimeError(f"the v2 engine in {mac} lacks settle() and the worker's stop job (an older copy, such as the Hugging Face "
                           "package's engine.py): unset SOPHON_MAC_V2_DIR to use mac_v2/ from a current checkout (mac_v2/README.md)")
    # no sys_prompt: the v2 Brain reads a sys_prompt path that does not exist as the prompt text itself
    brain = engine.Brain(root, lang=lang, voice=voice)
    if brain.tts.sample_rate != OUT_SR:
        raise RuntimeError(f"the v2 talker runs at {brain.tts.sample_rate} Hz; the gateway expects {OUT_SR} Hz")
    brain.warmup()
    engine.settle(brain)   # warmup ran on this thread: leave no lazy MLX array for the first conversation's worker thread
    MlxEngine.brain, MlxEngine.lang = brain, lang


def _live_session_class():
    """The v2 Session plus the four hooks MlxAdapter calls on the v1 Session: stopped, close(), interrupt(), tool_result()."""
    from engine import Session

    class LiveSession(Session):
        def __init__(self, brain, play, log):
            self.stopped = threading.Event()   # before Session.__init__, which starts the worker
            super().__init__(brain, play, log=log)

        def _worker(self):
            try:
                super()._worker()                # returns on a ("stop", None) job
            finally:
                self.stopped.set()

        def close(self):
            """Cut the reply in progress, so the worker is back at its queue within a clause, then end the worker after the
            jobs queued before this one."""
            with self.lock:
                if self.reply is not None:
                    self.reply["cancel"] = True
            self.jobs.put(("stop", None))

        def interrupt(self):
            """A client's response.cancel, cut as Session.type_text cuts a reply: what was heard stays in the history.
            False when there is nothing to cut (no reply, already cut, or played to the end)."""
            with self.lock:
                r = self.reply
                now = time.time()
                if r is None or r["cancel"] or (r["done"] and r["t_out"] is not None and now - r["t_out"] - 0.25 >= r["gen_s"] - 0.3):
                    return False
                r["cancel"] = True
                if r["t_out"] is not None and r.get("entry") is None:
                    played = max(0.0, now - r["t_out"] - 0.25)
                    r["cut"] = (played, max(0.0, min(1.0, played / max(r["gen_s"], 1e-3))))
            self.play(None)
            return True

        def tool_result(self, call_id, output, speak=True):
            return False                         # no function calling on v2 yet: no call is ever waiting

    return LiveSession


class MlxV2Adapter(MlxAdapter):
    """One conversation on the v2 Mac engine. send_audio, say, cancel, tool_result, close and the event stream (_put,
    _rid_now, _play) are MlxAdapter's; start, set_instructions and _log differ."""

    async def start(self, *, instructions: str, voice: str, lang: str, tools: list, history: list, tts_lang: str = "", turn_mode: str = "") -> None:
        self._note_live_args(lang, tts_lang, turn_mode)   # the GPT-Live face's arguments (MlxAdapter): logged, not applied
        if MlxEngine.brain is None:
            raise RuntimeError("the v2 Mac engine is not loaded")
        if MlxEngine.busy:                       # as MlxAdapter.start: wait (bounded) for the previous conversation's worker
            wait_s = _slot_wait_s()
            log.info("mac engine v2: waiting up to %.1f s for the previous conversation to give the model back", wait_s)
            MlxEngine.free.clear()
            await asyncio.to_thread(MlxEngine.free.wait, wait_s)
        if self._closed:
            raise RuntimeError("the session closed while waiting for the Mac engine")
        if MlxEngine.busy:
            raise RuntimeError("the Mac engine holds one conversation at a time")
        MlxEngine.busy = self._owns = True
        if lang != MlxEngine.lang:
            log.warning("the model was loaded for %r and the session asks for %r: keeping %r", MlxEngine.lang, lang, MlxEngine.lang)
        if history:
            log.warning("the Mac engine does not carry a text history over (%d messages ignored)", len(history))
        if tools:
            log.warning("mac engine v2: function calling is not available yet; %d declared tools are ignored", len(tools))
        if instructions:
            self._note_instructions()
        self.loop = asyncio.get_running_loop()
        self.cfg["extra_body"] = {"tools": tools, "language": lang, "history": history}
        self.sess = _live_session_class()(MlxEngine.brain, self._play, log=self._log)

    def _note_instructions(self) -> None:
        if not getattr(self, "_instructions_noted", False):
            self._instructions_noted = True
            log.info("mac engine v2: session instructions are not applied; the model keeps the system prompt it was loaded with")

    async def set_instructions(self, text: str):
        """Accepted and not applied (the v2 Brain builds its system prompt into its caches when it loads), as the language and
        the history are kept at the start: logged once per session."""
        self._note_instructions()
        return True, None

    def _log(self, m: str) -> None:
        e = json.loads(m)
        if e.get("ev") == "reply_done" and not e.get("cancelled") and e.get("text"):
            self._on_text(e["text"])             # no on_text on v2: the reply's text comes once, ahead of its done
        super()._log(m)

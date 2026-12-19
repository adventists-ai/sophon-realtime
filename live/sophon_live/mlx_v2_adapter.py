"""The v2 Mac engine (Sophon-Realtime-v2 MLX, mac_v2/engine.py) as a gateway engine.

MlxV2Adapter has the same methods and event stream as MlxAdapter (mlx_adapter.py), which it subclasses: only what differs on
v2 is here, and mlx_adapter.py is unchanged. The model is loaded once per process (load_v2) into the same one-conversation
slot (MlxEngine). Select it with SOPHON_MAC_VERSION=2. The engine comes from this repository's mac_v2/; SOPHON_MAC_V2_DIR
names another folder with a v2 engine.py instead (it needs the same settle() and stop job as mac_v2/).

Function calling (off by default; SOPHON_MAC_V2_TOOLS=1 turns it on when the engine loads): when the session declares tools,
each turn goes through the tool path (mac_v2/v2_tools.py). The first
decoded token decides whether the reply is a call or speech, so nothing is spoken before a call. A call goes to the client as
a function call in the response of the reply that made it, and that response ends at once (call_response_end); the answer to
its result is spoken as a new response. With SOPHON_TOOL_FILL=1 a short line ("Let me check.") in the turn's language is said when
a call is decided, in the call's response. The session instructions make the tool path's system prompt. Its settings are read
once, when the engine loads (mac_v2/tool_config.py). Without declared tools the engine's own reply path runs.

Not available on v2 yet:
- session instructions without tools: the model keeps the system prompt it was loaded with (system_<lang>.txt in the model
  folder, else mac_v2/system_en.txt);
- text while a reply is spoken, without tools: the reply's text is sent once, when it has been generated, and not for a cut
  reply (with tools it is sent as it is written).
Carried over from MlxAdapter: the voice and the language are those the model was loaded with, and a history passed at the
start is ignored. The voice is a built-in name or, set by whoever starts the gateway (--mlx-voice), a reference recording
the engine clones at load (voice_reference); a client's voice setting never reaches the engine."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
import uuid

from sophon_live.mlx_adapter import TOOL_TIMEOUT_S, MlxAdapter, MlxEngine, _slot_wait_s

log = logging.getLogger("sophon_live.mlx")
OUT_SR = 24000                               # the gateway's output rate; the v2 Session also counts in 24 kHz samples
ONSET_CANCEL_S = 2.0                         # a tool turn that has said nothing for this long is cancelled when the user speaks again
VOICE_EXT = (".wav", ".flac")                # --mlx-voice with one of these endings, or with a path separator, is a recording to clone
VOICE_MIN_S, VOICE_MAX_S = 3.0, 12.0         # mac_v2/README.md: 3-12 s of one speaker (the engine reads the first 12 s)
SPEAKER_ENCODER = "speaker_encoder.safetensors"


def mac_v2_dir() -> str:
    """The folder the v2 engine is imported from: SOPHON_MAC_V2_DIR when set, else this repository's mac_v2/."""
    d = os.environ.get("SOPHON_MAC_V2_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mac_v2")
    return os.path.realpath(d)


def tools_on() -> bool:
    """SOPHON_MAC_V2_TOOLS=1 turns function calling on. Off (the default) the tool path is not imported and the engine is loaded as
    before: declared tools are ignored with a warning and every turn takes the engine's own reply path."""
    return os.environ.get("SOPHON_MAC_V2_TOOLS", "0") == "1"


def _tool_modules(mac: str):
    """(ToolBrainMixin, ToolConfig) from the v2 folder `mac`, or None when that folder has no tool path (an older copy)."""
    if not all(os.path.isfile(os.path.join(mac, f)) for f in ("v2_tools.py", "tool_config.py")):
        return None
    import tool_config
    import v2_tools
    for m in (v2_tools, tool_config):
        if os.path.dirname(os.path.realpath(getattr(m, "__file__", "") or "")) != mac:
            raise RuntimeError(f"'{m.__name__}' was already imported from {getattr(m, '__file__', '?')}, not from {mac}")
    return v2_tools.ToolBrainMixin, tool_config.ToolConfig


def _recording_seconds(path: str) -> float:
    import wave
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):               # FLAC, float WAV: soundfile reads those (the engine needs it for cloning anyway)
        import soundfile
        return float(soundfile.info(path).duration)


def voice_reference(voice: str, root: str, mac: str) -> str | None:
    """None for a built-in voice name. For a reference recording to clone (a value with a path separator or ending in .wav or
    .flac), its real path, after checking here what the engine would otherwise fail on late or not at all: the file exists
    (the engine takes a missing file for a voice name), it is long enough, and the model folder or the engine folder has the
    speaker encoder. The value comes from the command line of whoever starts the gateway, never from a client."""
    v = voice or ""
    if os.sep not in v and not v.lower().endswith(VOICE_EXT):
        return None
    path = os.path.realpath(os.path.expanduser(v))
    if not os.path.isfile(path):
        raise RuntimeError(f"--mlx-voice {voice}: no such recording (give a built-in voice name, or a {VOICE_MIN_S:g}-{VOICE_MAX_S:g} s WAV or FLAC of one speaker)")
    if not any(os.path.isfile(os.path.join(d, SPEAKER_ENCODER)) for d in (root, mac)):
        raise RuntimeError(f"cloning a voice needs {SPEAKER_ENCODER} in {root} (or in {mac}): it is in the current "
                           "Sophon-Realtime-v2-29B-MLX package (mac_v2/README.md, \"Voice cloning\")")
    try:
        seconds = _recording_seconds(path)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"--mlx-voice {voice}: not a readable WAV or FLAC ({e})") from e
    if seconds < VOICE_MIN_S:
        raise RuntimeError(f"--mlx-voice {voice}: {seconds:.1f} s is too short to clone a voice from (at least {VOICE_MIN_S:g} s)")
    if seconds > VOICE_MAX_S:
        log.warning("mac engine v2: the voice recording is %.1f s long; the engine uses its first %g s", seconds, VOICE_MAX_S)
    log.info("mac engine v2: cloning the voice of %s (%.1f s) for every conversation of this process", os.path.basename(path), min(seconds, VOICE_MAX_S))
    return path


def load_v2(root: str, lang: str, voice: str) -> None:
    """Load the v2 model into the shared slot, once per process, in place of MlxEngine.load. Refuses to start, with a message
    that says why, when the folder has no engine.py, when another engine module is already imported, or when the v2 engine
    lacks the two changes this adapter needs (settle() after each worker job, and a worker that ends on a stop job), as an older
    copy such as the Hugging Face package's own engine.py does. The tool path's settings are read here, once. `voice` is a
    built-in name or a reference recording to clone (voice_reference)."""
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
    voice = voice_reference(voice, root, mac) or voice   # before the 20 GB load: a bad recording fails in a second
    tools, fills = (_tool_modules(mac) if tools_on() else None), {}
    if tools is None:
        brain_cls, config = engine.Brain, None
        if tools_on():
            log.warning("mac engine v2: %s has no tool path (v2_tools.py); declared tools will be ignored", mac)
        else:
            log.info("mac engine v2: function calling is off (SOPHON_MAC_V2_TOOLS=1 turns it on); declared tools will be ignored")
    else:
        mixin, config_cls = tools

        class ToolBrain(mixin, engine.Brain):
            _fresh_cache = staticmethod(engine.make_prompt_cache)
        brain_cls, config = ToolBrain, config_cls.from_env()
    # no sys_prompt: the v2 Brain reads a sys_prompt path that does not exist as the prompt text itself
    brain = brain_cls(root, lang=lang, voice=voice)
    if brain.tts.sample_rate != OUT_SR:
        raise RuntimeError(f"the v2 talker runs at {brain.tts.sample_rate} Hz; the gateway expects {OUT_SR} Hz")
    brain.warmup()
    if config is not None and config.call_fill:
        from tool_fill import cache_fills
        fills = cache_fills(brain)
    engine.settle(brain)   # warmup ran on this thread: leave no lazy MLX array for the first conversation's worker thread
    MlxEngine.brain, MlxEngine.lang = brain, lang
    MlxEngine.tool_config, MlxEngine.fills = config, fills


def _live_session_class():
    """The v2 Session plus the four hooks MlxAdapter calls on the v1 Session (stopped, close(), interrupt(), tool_result()),
    and the tool path for sessions that declare tools."""
    from engine import Session

    class LiveSession(Session):
        def __init__(self, brain, play, log, adapter=None):
            self.stopped = threading.Event()   # before Session.__init__, which starts the worker
            self.adapter = adapter
            self._calls = threading.Lock()
            self._waiting = {}                 # call_id -> (event, [output]) while a turn waits for that result
            self._unanswered = {}              # call_id -> time announced; cleared by any result for it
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

        # ------------------------------------------------------------------------------------------------------- tool results
        def tool_result(self, call_id, output, speak=True):
            """The client's result for a call. Any result clears the call from the pending set; a result for the call a turn is
            waiting on is answered (True). speak=False (the gateway's "more results follow" for several outputs in one
            response.create) doesn't hold it back: a tool turn makes one call, so its own result is the one it waits for."""
            if not isinstance(call_id, str):
                return False
            with self._calls:
                self._unanswered.pop(call_id, None)
                w = self._waiting.get(call_id)
                if w is None or w[0].is_set():   # a waiting turn takes its result even with speak=False: it made one call
                    return False
                w[1].append(output)
                w[0].set()
                return True

        def has_unanswered(self):
            """True while a call of this conversation has had no result and is younger than ToolConfig.unanswered_ttl_s."""
            ttl = MlxEngine.tool_config.unanswered_ttl_s
            now = time.monotonic()
            with self._calls:
                for k in [k for k, t in self._unanswered.items() if now - t > ttl]:
                    del self._unanswered[k]
                return bool(self._unanswered)

        def _consult(self, call, cancelled, rid):
            """Send `call` to the client in the response of reply `rid`, end that response, and wait for the result: the output,
            or None on timeout (SOPHON_LIVE_TOOL_TIMEOUT) or cancel."""
            a = self.adapter
            cid = call["id"]
            ready, out = threading.Event(), []
            with self._calls:                     # registered before the call is announced: a fast result cannot be missed
                self._waiting[cid] = (ready, out)
                self._unanswered[cid] = time.monotonic()
            try:
                if cancelled():                   # never announced: nobody will answer it, so it doesn't count as pending
                    with self._calls:
                        self._unanswered.pop(cid, None)
                    return None
                a._put({"t": "tool_call", "call_id": cid, "name": call["name"], "arguments": call["arguments"], "rid": rid})
                a._put({"t": "call_response_end", "rid": rid})     # the answer comes as a new reply: nothing more is said in this one
                end = time.monotonic() + TOOL_TIMEOUT_S
                while not cancelled() and time.monotonic() < end:
                    if ready.wait(0.05):
                        return out[0]
                return None
            finally:
                with self._calls:
                    self._waiting.pop(cid, None)

        # ------------------------------------------------------------------------------------------------------- turns
        def _run_reply(self, r):
            a = self.adapter
            if a is None or not a._tools_on():
                return super()._run_reply(r)
            return self._run_tool_reply(r)

        def _fill(self, lang, rid, cancelled, text=True):
            """The fill line in the turn's language, in the response of the call's reply: cached at load, else synthesized now
            (and cached when usable). text False: audio only (a spoken lead-in's text already stands in the response)."""
            from tool_fill import FILL, fill_tag, synth_fill
            a = self.adapter
            tag = fill_tag(lang, getattr(self.b, "tts_lang", "english"))
            pcm = MlxEngine.fills.get(tag)
            if pcm is None:
                pcm, _ = synth_fill(self.b, tag, cancelled, emit=lambda x: a._put({"t": "audio", "pcm": x, "sr": OUT_SR, "rid": rid}))
                if pcm is not None:
                    MlxEngine.fills[tag] = pcm
                if not cancelled() and text:
                    a._put({"t": "text", "delta": FILL[tag], "rid": rid})
            elif not cancelled():
                if text:
                    a._put({"t": "text", "delta": FILL[tag], "rid": rid})
                a._put({"t": "audio", "pcm": pcm, "sr": OUT_SR, "rid": rid})

        def _run_tool_reply(self, r):
            """One turn on the tool path: decide (call or speech, speech spoken while it is written); for a call, send it,
            wait for its result and speak the answer to it as a new response; a timeout, or a turn that produced nothing to
            say, gets a fixed reply in the turn's language."""
            from lang_tag import tts_lang_of
            from tool_fill import call_lang
            from tool_speech import PlaybackClock, SpeechStream, rel_times
            a = self.adapter
            cfg = MlxEngine.tool_config
            with self.lock:
                r["started"] = True
                r["tool"] = True
            instructions, tools = a._tool_settings()
            self.b.configure(instructions, tools, config=cfg)
            cancelled = lambda: r["cancel"] or a._closed
            cur = {"rid": a._rid_now()}           # the reply's response; the answer to a call gets a new one
            t0 = time.time()
            answer, failed = "", False
            spoke = {"any": False, "lang": a.last_lang}      # a tie in the language tag keeps the conversation's language
            clock = PlaybackClock()                          # one playback clock for the whole turn (decide and result pass)
            TL = {"start": time.monotonic()}
            self.b.timing_log = []

            def emit(x):
                if cancelled() or not len(x):
                    return
                if r["t_out"] is None:
                    r["t_out"] = time.time()
                    self.ev("first_audio", after_silence_s=round(r["t_out"] - r["t_sil"], 3), since_start=round(r["t_out"] - t0, 3), tool=True)
                r["gen_s"] += len(x) / OUT_SR
                a._put({"t": "audio", "pcm": x, "sr": OUT_SR, "rid": cur["rid"]})

            def on_text(d):
                if not cancelled() and d:
                    a._put({"t": "text", "delta": d, "rid": cur["rid"]})

            def speaker():
                # nothing is spoken until the reply is classified as speech; the first sentence is streamed into the talker word
                # by word, later ones are synthesized whole
                return SpeechStream(self.b, emit, cancelled, on_text=on_text, lang=spoke["lang"], clock=clock, lang_of=tts_lang_of,
                                    frame_cap=cfg.tts_frame_cap)

            def heard(sp):
                spoke["any"] = sp.any
                spoke["lang"] = sp.lang or spoke["lang"]

            early = {"done": False}                         # the line started while the call was being written

            def on_call(q):
                # ToolConfig.early_fill: the first token was <tool_call>; the line's language from the question's first words,
                # else the conversation's. Only a line cached at load is played here (synthesis would stall the decode).
                from tool_fill import FILL, fill_tag
                if cancelled():
                    return
                lang = tts_lang_of(q, None) if q and q.strip() else None
                tag = fill_tag(lang or spoke["lang"] or a.last_lang, getattr(self.b, "tts_lang", "english"))
                pcm = MlxEngine.fills.get(tag)
                if pcm is None:
                    return
                a._put({"t": "text", "delta": FILL[tag], "rid": cur["rid"]})
                a._put({"t": "audio", "pcm": pcm, "sr": OUT_SR, "rid": cur["rid"]})
                early.update(done=True, tag=tag)
                TL["early_fill"] = time.monotonic()
                log.info("mac engine v2: early line %s (question words %d)", tag, len((q or "").split()))

            from tool_config import early_words
            try:
                msgs, audio = self.b.tool_messages(self.history, (r["ukey"], r["user"]))
                sp = speaker()
                call, answer, _ = self.b.decide_stream(msgs, audio, cancelled, speech=sp, cautious=self.has_unanswered(),
                                                       on_call=on_call if cfg.call_fill and early_words(cfg.early_fill) is not None else None)
                heard(sp)
                TL["decided"] = time.monotonic()
                lead = bool(call) and spoke["any"]          # a spoken lead-in came before the call (ToolConfig.promise_call)
                # decide_stream has already finished the lead-in (speech.end runs before the call is decoded), so nothing
                # synthesizes it later: lead_audio False means the lead-in reached the client as text only, without a sample,
                # and the cached line's audio below is the one holding line (never the line and then the lead-in)
                lead_audio = lead and r["t_out"] is not None
                lead_how = next((d.get("lead_in") for d in reversed(getattr(self.b, "timing_log", [])) if d.get("lead_in")), None)   # this decision's entry (the log starts empty each turn)
                if lead_how:
                    log.info("mac engine v2: lead-in %s, call %s, lead-in audible %s", lead_how, "taken" if call else "none",
                             lead_audio)
                if call:
                    spoke["any"] = False
                    spoke["lang"] = call_lang(call, spoke["lang"])     # the turn's language: the user's words in the call
                    log.info("mac engine v2: function call %s", call["name"])
                if call and cfg.call_fill and not cancelled() and not early["done"] and not lead_audio:   # never a second line
                    self._fill(spoke["lang"], cur["rid"], cancelled, text=not lead)   # an audible lead-in is the holding line
                if call and not cancelled():
                    output = self._consult(call, cancelled, cur["rid"])
                    TL["result"] = time.monotonic()
                    if cancelled():
                        return
                    cur["rid"] = a._rid = "resp_" + uuid.uuid4().hex[:16]
                    if output is None:
                        answer = self.b.timeout_text(spoke["lang"])
                    else:
                        sp = speaker()
                        answer, _ = self.b.format_result_stream(msgs, audio, call, output, cancelled, speech=sp)
                        heard(sp)
                if not cancelled():
                    if not spoke["any"]:                 # nothing spoken while decoding: say the answer (or a fixed reply) whole
                        answer = answer or self.b.fallback_text(spoke["lang"])
                        lang = tts_lang_of(answer, spoke["lang"] or getattr(self.b, "tts_lang", "english"))
                        on_text(answer)
                        self.b.speak_text(answer, emit, cancelled, lang=lang)
                        spoke["lang"] = lang
                    with self.lock:
                        if not cancelled():
                            self._commit(r, None, answer)
                            self.last_said = answer
            except Exception:
                failed = True                            # the worker reports the error event after this
                raise
            finally:
                if spoke["lang"]:
                    a.last_lang = spoke["lang"]
                r["text"] = answer
                r["done"] = True
                if log.isEnabledFor(logging.DEBUG):
                    b0 = TL["start"]
                    log.debug("tool turn timing %s", json.dumps({
                        "stages": {k: (round(v - b0, 3) if isinstance(v, float) else v) for k, v in TL.items()},
                        "decodes": [rel_times(d, b0) for d in getattr(self.b, "timing_log", [])]}))
                status = "cancelled" if r["cancel"] else ("failed" if failed else "completed")
                a._put({"t": "done", "rid": cur["rid"], "status": status})
                if a._rid == cur["rid"]:
                    a._rid = None
                self.ev("reply_done", text=answer, audio_s=round(r["gen_s"], 2), cancelled=r["cancel"], failed=failed, tool=True,
                        sec=round(time.time() - t0, 2), hist=len(self.history))

        def _onset(self):
            r = self.reply
            # a tool turn that has said nothing yet (a call waiting for its result can take many seconds) is cancelled when the
            # user speaks again after ONSET_CANCEL_S; the engine's own merge rule covers only its short merge window. A reply
            # still queued behind the worker's current job has no "started" yet and is left to the engine.
            if (r is not None and r.get("tool") and r.get("started") and r["t_out"] is None and not r["done"] and not r["cancel"]
                    and time.time() - self.t_reply >= ONSET_CANCEL_S):
                r["cancel"] = True
                self.play(None)
            super()._onset()

    return LiveSession


class MlxV2Adapter(MlxAdapter):
    """One conversation on the v2 Mac engine. send_audio, say, cancel, tool_result, close and the event stream (_put,
    _rid_now, _play) are MlxAdapter's; start, set_instructions and _log differ."""

    last_lang = None                             # codec tag of the last spoken tool-path utterance (a tie keeps it)

    async def start(self, *, instructions: str, voice: str, lang: str, tools: list, history: list, tts_lang: str = "", turn_mode: str = "") -> None:
        self._note_live_args(lang, tts_lang, turn_mode)   # the GPT-Live face's arguments (MlxAdapter): logged, not applied
        if MlxEngine.brain is None:
            raise RuntimeError("the v2 Mac engine is not loaded")
        with_tools = bool(tools) and getattr(MlxEngine, "tool_config", None) is not None
        if with_tools:
            from v2_tools import usable_tools
            with_tools = bool(usable_tools(tools)[0])  # a list that isn't one is refused before the slot is taken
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
        if tools and getattr(MlxEngine, "tool_config", None) is None:
            log.warning("mac engine v2: function calling is not available (it is off without SOPHON_MAC_V2_TOOLS=1); %d declared tools "
                        "are ignored", len(tools))
        elif tools and not with_tools:
            log.warning("mac engine v2: none of the %d declared tools can be called (%s); they are ignored", len(tools),
                        "; ".join(self._dropped(tools)))
        elif with_tools:
            log.info("mac engine v2: function calling with %d declared tools", len(tools))
        self._instructions = instructions or ""
        if instructions and not with_tools:
            self._note_instructions()
        self.loop = asyncio.get_running_loop()
        self.cfg["extra_body"] = {"tools": tools, "language": lang, "history": history}
        self.sess = _live_session_class()(MlxEngine.brain, self._play, log=self._log, adapter=self)

    def _usable(self) -> list:
        """The declared tools the tool path can call; a dropped one is logged once per session."""
        from v2_tools import usable_tools
        try:
            usable, dropped = usable_tools(self.cfg["extra_body"].get("tools") or [])
        except ValueError:
            return []
        noted = self.__dict__.setdefault("_dropped_noted", set())
        for d in dropped:
            if d not in noted:
                noted.add(d)
                log.warning("mac engine v2: %s; that tool is ignored (string, number, integer and boolean parameters only)", d)
        return usable

    def _dropped(self, tools) -> list:
        from v2_tools import usable_tools
        return usable_tools(tools)[1]

    def _tools_on(self) -> bool:
        return getattr(MlxEngine, "tool_config", None) is not None and bool(self._usable())

    def _tool_settings(self):
        """(instructions, tools) for the next tool turn, as the session last set them: the tools the tool path can call."""
        return getattr(self, "_instructions", ""), self._usable()

    def _note_instructions(self) -> None:
        if not getattr(self, "_instructions_noted", False):
            self._instructions_noted = True
            log.info("mac engine v2: session instructions are not applied; the model keeps the system prompt it was loaded with")

    async def set_instructions(self, text: str):
        """With declared tools: the new instructions and tools apply from the next turn (tools the tool path can't call are left
        out and logged), (False, error) for a tool list that isn't a list.
        Without: accepted and not applied (the v2 Brain builds its system prompt into its caches when it loads), as the language
        and the history are kept at the start: logged once per session."""
        tools = self.cfg["extra_body"].get("tools")
        if tools and getattr(MlxEngine, "tool_config", None) is not None:
            from v2_tools import usable_tools
            try:
                usable_tools(tools)
            except ValueError as e:
                return False, {"message": f"invalid tools: {e}"}
        if self._tools_on():
            self._instructions = text or ""
            return True, None
        self._note_instructions()
        return True, None

    def _log(self, m: str) -> None:
        e = json.loads(m)
        if e.get("ev") == "reply_done" and e.get("tool"):
            return                               # the tool path sent its own text and done, in the responses they belong to
        if e.get("ev") == "reply_done" and not e.get("cancelled") and e.get("text"):
            self._on_text(e["text"])             # no on_text on v2: the reply's text comes once, ahead of its done
        super()._log(m)

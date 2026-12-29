# v2 runtime changelog

## v2.1.0 and before (v2-unify)
- One engine for every v2 deployment: the online gateway (v2gw-1.0.1), the Live / harness backend (v2h-0.1.4) and the open
  package's gateway are merged into `engine/gateway.py`; turn-taking moved to `core/turn.py` with every decision unchanged
  (equivalence: 800 synthetic sessions, 0 differences).
- Protocol: a bad event gets an error event and the session stays open; `response.cancel` with nothing active and a
  `tool_result` for an unknown call answer with errors.
- Client tools with progress results (`final=false`), verbatim `session.say`, `session.note` (from the harness backend).
- Listener's sounds (`BACKCHANNEL=1`, off by default): short acknowledgments the model writes itself at a pause; the formal reply
  waits a moment longer and goes on from them, so it no longer talks over a user who only paused between two sentences.
- New switches, off by default: `SIDE_GATE` (+ `TURN_QV=3`), `META_CUT`, `PAD_MAX`.
- Tool sessions: the speaker's copies of a tool call (`<tool_call>`/`<function=…>` markup, `name(arg=…)`, `[called …`) are cut
  inside `clause()`, before they reach the talker. With character streaming they were read aloud as seconds of noise that no
  text log showed, and every `session.say` queued behind that audio. Sessions without tools are unchanged.

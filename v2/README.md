# Sophon-Realtime v2: the full-duplex runtime

The weights alone are a speech-in, speech-out realtime model. What makes them full-duplex is the runtime in this directory:
DuplexJev answers a turn question ("has the user finished?") at pauses, and the runtime decides from those answers when to speak,
when to stop, when a sound is only a backchannel, and how a cut reply goes on. Both parts ship together; deployments set
environment variables, they do not change this code.

| Path | What it is |
|---|---|
| `core/turn.py` | Turn-taking as a pure state machine (no network, no event loop): energy VAD, turn-question checkpoints, release, fallback, barge-in, merge, side gate. Engines feed audio and answers and carry out the actions it returns. |
| `core/backchannel.py` | The listener's sounds (`BACKCHANNEL=1`): when one is due, which were made, the ones kept for the session, the load limit. |
| `engine/gateway.py` | The engine: `ws /v1/realtime` (OpenAI Realtime events), `/v1/chat/completions`, thinker + speaker "think while speaking", streaming speech, vision, client tools, verbatim says, notes. |
| `engine/prompts/` | System prompts, the turn questions (`turn_q.json`: the 6-option question used with `TURN_QV=3`). |
| `release.env`, `package/` | The released settings, and the files that make a package around the weights (`gateway.py`, `serve.sh`, `warmup.py`, `client_example.py`); `python3 v2/package/build.py PACKAGE_DIR` copies the runtime into one. |
| `tests/` | `equiv_turn.py` (decision-by-decision equivalence against a reference engine), `test_turn_side.py`, `protocol/gwerr_test.py`, `bc_test.py`, `simthr.py`. |

The GPT-Live face (`/v1/live/sessions`) is `../live/` with `--engine-type v2`.

## Turn-taking switches (environment)

Defaults below are the engine's own. The packages on Hugging Face / ModelScope start it with [`release.env`](release.env), the settings the release is benchmarked with
(`TURN_THRS=0.7,0.6,0.5,0.35,0.25,0.15`, `TURN_QLANG=zh`, `FALLBACK=2.0`, `VAD_K=4`, `LONG_HOLD=0.5`, `FILL_HIST=0`, `FILL_ONCE=1`, `META_CUT=1`, `TOOL_FIRST=1`, `TOOL_QUICK=1`, `TOOL_LATE=1`, `BACKCHANNEL=1`). To start the engine from this repository the same way:
`set -a; . v2/release.env; set +a; python v2/engine/gateway.py`.

| Variable | Default | Meaning |
|---|---|---|
| `TURN_CHECKS` / `TURN_THRS` | `0.2,0.35,0.5,0.8,1.3,2.0` / `0.8,0.7,0.55,0.4,0.3,0.2` | seconds of silence at which the turn question is asked, and the P(finished) that releases the reply |
| `FALLBACK` | `1.4` | seconds of silence after which a reply is released whatever the model says |
| `BARGE_MS` | `450` | user voice over a playing reply needed to stop it |
| `TURN_QV` | `1` | `3` = the 6-option turn question (adds "only conditions so far" and "side talk / background") |
| `SIDE_GATE` | `0` | `1` = backchannels and side talk neither stop a reply nor get answered; a reply they cut goes on (`SIDE_RESUME`, `BC_DROP`, `SIDE_THR` 0.5, `SIDE_THR_IDLE` 0.9). Needs `TURN_QV=3`. |
| `BARE_DEFAULT` | `0` | `1` = a session without instructions gets no identity text; who the model is comes from the weights. `extra_body.think_instructions` in `session.update` gives the thinker its own system prompt (unset = the same as `instructions`). |
| `FILL_HIST` / `FILL_ONCE` | `1` / `0` | `FILL_HIST=0`: a filler the engine started ("Let me…") is spoken but not kept in the history, so later replies do not copy it. `FILL_ONCE=1`: a filler already spoken in the session is not spoken again; the reply waits quietly for the thought. |
| `TOOL_FIRST` | `0` | `1` = with tools declared nothing is said until the thinker has decided; a call is announced with one fixed line (`TOOL_FILL_EN` "Let me check." / `TOOL_FILL_ZH`) and the answer goes on from the result. `0` = the speaker opens the reply while the thinker decides: faster, but with a character prompt it can refuse ("I can't check live weather") a request the thinker then calls a tool for. A session chooses with `extra_body.engine.tool_first`; a session that sets `silent_tools` (computer use, SGLive: the model words its own "On it") gets `0` unless it asks for `1`. |
| `TOOL_QUICK` | `0` | `1` = where `TOOL_FIRST` is on, the thinker first sorts the request with one letter (about 0.1 s, `prompts/tool_quick.txt`): it can be answered right away, one of the tools does it, or nothing here can do it. The reply starts at once in all three cases, with "Let me …" / "I can't …" given as its first words in the last two. No clear letter: it waits for the thought. Per session: `extra_body.engine.tool_quick` |
| `TOOL_LATE` | `0` | `1` = the user talked over a reply that was waiting for a tool and asked for something else: the result of the first call is told when it comes, once nobody is speaking. The model leaves it out when the user has cancelled or changed that request; a later reply that makes the same call takes the result over. Not after `response.cancel`, and not with `speak: false` or `silent_tools`. `0` = that result is dropped. |
| `BC_OFF_HOLD` | `0.5` | Only with `BACKCHANNEL=1`: seconds a reply waits after a long utterance (`LONG_S`) that got no listener's sounds, because the machine is busy or the session turned them off. `LONG_HOLD` counts if it is longer. |
| `BACKCHANNEL` | `0` | `1` = at a pause the model writes what a listener does now: a letter, which is the turn decision, and a short sound ("Mm-hm", "Okay", "Oh no") that is played while the reply waits 0.75–1.1 s in case the user goes on; a question is answered at once. No phrase list for any language. Each sound is its own response, marked `metadata: {"backchannel": true}`. `BC_SESSION_OPT=1` (default `0`) lets a session choose with `extra_body.engine.backchannel` (`true` / `false`); otherwise only `false` is taken: a session may always turn the sounds off. The Live gateway turns them off. `BC_MAX_TALKING` (4): with more users talking at once, new utterances are handled as with `0`. `BC_GAIN` (0.75): loudness of the sounds. |
| `LOOK_THR` | `-1` | The look gate, for sessions with a camera. `-1` = off: every reply carries the newest frame. `0`–`1`: while a reply is prepared the model is asked, in one token, whether what the user said needs the picture, and the frame goes along only from this probability on (`0.1` is the tested value; lower = the picture is missed less often and brought up unasked more often). An answer that fails or takes longer than `LOOK_WAIT` (`0.6` s) counts as needed. One session: `extra_body.engine.look_thr`. |
| `META_CUT` | `0` | `1` = a filler the speaker continues with talk about its own instructions is not spoken |

## Changing behaviour
New behaviour comes in behind a switch that is off by default, with an equivalence run (`tests/equiv_turn.py`: every decision
unchanged with the switch off), replay and benchmark numbers, then a canary before it becomes the default.

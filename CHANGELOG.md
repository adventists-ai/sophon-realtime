# Changelog

One version number for each Sophon-Realtime family (v1: Tag, Flash, E2E; v2: 29B, 29B-4bit, 29B-MLX, 29B-GGUF): the code in this
repository, the weights on Hugging Face / ModelScope (git tags with the same name, so `revision="v2.0.2"` pins a build) and the
`sophon-realtime` package on PyPI. Each entry says which builds changed. Second digit: new features or new weights; third digit: fixes only.

## Next (after v2.1.0)

- **A reply no longer ends before it has begun.** When the speaker wrote nothing three times in a row, the reply was closed as finished, and the thought was cut before it
  called its tool: the user heard only "Okay" and nothing happened. The v2.2 speaker waits for the thinker in silence, so it met this limit often. Now the thought is awaited
  (at most `END_MAX`) as long as it is not complete. Voice-controlled game sessions on the v2.2 Preview: 8 of 53 finished replies did nothing before; after the change the same
  state came up 9 times in 41 replies and the tool was called every time.
- **Live gateway: `session.response.cancel` in full duplex** stops the current reply only, like the user talking over it. Until now nothing was heard for the rest of the
  session: the cancel closed a gate that only a commit or a say opens again, and full duplex has no commits. Delegations that are open go on, and their results are said.
  Half duplex is unchanged. `SOPHON_LIVE_DUPLEX_CANCEL=0` brings the old behaviour back.
- **The look gate** (`LOOK_THR`, off by default; v2 engine). With a camera on, every reply carried the newest frame, and the model kept bringing up what it saw.
  With `LOOK_THR=0.1` it is asked first, while the reply is prepared, whether what the user said needs the picture; if not, the frame stays out.
  Replayed camera sessions (28 conversations, off → on): the picture brought up unasked in 43% → 14% of replies; questions about a card in view 32/32 → 32/32 right;
  first sound of small talk 0.82 → 0.80 s, of a question about the picture 0.88 → 1.14 s. On 2,019 labelled utterances it misses 9% of the questions about the picture
  (15% in languages other than Chinese and English); `LOOK_THR=0.08` misses fewer (6.5%) and lets more small talk through (21% instead of 14%).

## v2.1.0 (date set when it is tagged): the listener's sounds, and the unified runtime in the packages

Code only: the weights are those of v2.0.3. Changed: this repository, and the runtime files of `Sophon-Realtime-v2-29B` and `-29B-4bit`.
The MLX and GGUF packages have engines of their own and do not make the listener's sounds yet.

- **The listener's sounds** (`BACKCHANNEL`). When you only pause between two sentences, the model makes a short sound it writes itself
  ("Mm-hm", "Okay", "Oh no") instead of starting its reply; the reply waits 0.75–1.1 s and goes on from the sound. **On in the packages**
  (`v2/release.env`; `BACKCHANNEL=0 bash serve.sh …` turns it off), off when `v2/engine/gateway.py` is started by itself. With more than `BC_MAX_TALKING` (4) people talking at once it switches itself off.
  Replayed game sessions (synthetic speech, one H100), off → on:

  | sessions at once | replies that start while the user is still talking | first sound after an instruction | reply to an instruction | reply to a question |
  |---|---|---|---|---|
  | 1 (27 lines) | 12 → 3 | 0.60 → 0.63 s | 0.60 → 0.89 s | 0.90 → 0.43 s |
  | 4 (107 lines) | 51 → 8 | 0.80 → 0.57 s | 0.80 → 1.00 s | 0.68 → 0.72 s |

  Big Bench Audio, 400 questions, rule-based scoring with every disagreement read by hand: 390 right with the sounds, 390 without.
  Real users of our demo, split by session (86 with, 80 without): first sound 0.56 / 0.51 s median, 0.92 / 1.02 s at p90; replies interrupted 41% / 38%; no missed answers in either.
  Known: 8 of 136 sounds were in another language than the talk around them (an English "Mm-hm" in a Chinese one).
  Each sound is a response of its own with `metadata: {"backchannel": true}`; a client that counts or transcribes replies should skip those. A session turns
  them off with `extra_body: {"engine": {"backchannel": false}}`. The Live gateway does so for its sessions.
- **The packages run the same runtime as this repository.** `gateway.py` in the packages now starts `v2/engine/gateway.py` with the settings in `v2/release.env`
  (an environment variable that is already set wins); until now they shipped a gateway of 2026-12-09. `live/` is this repository's Live gateway, renamed from
  `sophon_live_v2` to `sophon_live`. `v2/package/build.py` puts the files into a package.
  Settings that differ from the v2.0.3 packages: `VAD_K` 3.5 → 4, `FILL_HIST=0`, `FILL_ONCE=1`, `META_CUT=1`.
- **`TOOL_FIRST=1`** (new switch, off in the engine, on in the packages): with tools declared the engine says nothing until the model has decided, as the packages did before.
  Without it, Live sessions with a character prompt refused lookups ("I can't check live weather") and did not say the result. 10 Live cases (7 lookups, 3 chats): all 7 results are said.
- **`TOOL_QUICK=1`** (new switch, off in the engine, on in the packages): with tools declared the reply no longer waits for the whole thought. The model first sorts the request with one letter,
  asked while the turn is being decided (about 0.1 s): it can be answered right away, one of the tools does it, or nothing here can do it. The reply starts at once in all three cases, in the last two with
  its first words given ("Let me …", "I can't …"), and the speaker is told which tools there are. 84 requests, four tools, package 29B on one H100, 3 sessions at a time:

  | | first sound, median | over 2 s | wrong openings (claims to do what it cannot, makes it up, or refuses what it then does) |
  |---|---|---|---|
  | thinks first (packages so far) | 2.48 s | 57 | 1 |
  | speaks at once (engine default) | 0.60 s | 21 | 14 |
  | `TOOL_QUICK=1` | 0.64 s | 6 | 0 |

  A result that comes after a finished opening line ("Let me check the news.") is always told. Live: "I'll check" no longer counts as having told the result.
- **A tool's result is always told.** Two cases ended in silence, every time (full duplex, Live gateway). You ask for the weather, talk over "Let me check", and ask for the time: the time was looked up and
  never said, because the speaker copied the turn before, which had ended on the same opening line. It is now asked for the result. And the weather, whose reply you had talked over, was dropped when it came:
  with **`TOOL_LATE=1`** (new switch, off in the engine, on in the packages) it is told once nobody is speaking, unless you have cancelled or changed that request.
  Live sessions with synthetic speech and a tool that answers after 1–14 s: the result the user was waiting for was told in 0 of 21 → 28 of 28 runs (7 situations, Chinese and English); after
  "never mind the weather, tell me a joke" the forecast stayed unsaid in 8 of 8.
- **The listener's sounds, when they are off for an utterance** (more than `BC_MAX_TALKING` people talking, or a session without them): with `LONG_HOLD=0` nothing held the reply back after a long
  utterance. It now waits `BC_OFF_HOLD` (0.5 s). No change at the released settings, where `LONG_HOLD` is 0.5 already.
- **The language of the sounds.** A session set to Chinese no longer opens with an English "Mm-hm" (the model writes one for a noise or a short word while nothing has been said yet); that sound is left out.
  Arabic, Russian and other scripts are told apart from Latin, so an Arabic sound is not used again in an English turn.
- **24 GB cards: the speech model starts again.** `serve.sh` wrote 0.083317 instead of 0.1417 as the memory share of the speech model's first stage on a 24 GB card with the
  4-bit defaults (reported with the fix by LuckyStep on Hugging Face).
- **Session options and plain chat** (#62): `extra_body.engine` sets `long_hold`, `twait`, `fallback`, `vad_k`, `direct_tools`, `fill_once`, `fill_hist`, `meta_cut` and
  `dedupe` for one session; `/v1/chat/completions` with `"raw": true` talks straight to the thinker.
- **Stopping** (#67, #70): `response.cancel` also stops a `session.say`, and a stopped say no longer holds back the next one.
- **Tool-call text is never read aloud** (#61).
- **The same command given twice is done twice.** A tool call with the same arguments as one from the last 30 s was answered with the old result and never sent ("feed it", later "feed it" again: "Done." and nothing happened). Now a result is
  reused only by the reply that replaces an interrupted one. In v2.0.1–v2.0.3 too.
- **SGLang-Omni's `/v1/realtime` events are taken too** (#74), so one client runs on both servers. Such a client gets each sentence as one text event (SGLive showed it twice).
- **Live**: noise suppression per session (`audio.input.noise_reduction`, #69).
- **Mac (`mac_v2/`, this repository)**: function calling (`SOPHON_MAC_V2_TOOLS=1`, #54), the engine as its own computer-use executor (`--mlx-executor`, #65), a recording as `--mlx-voice`
  clones that voice (#68), fade-in (#60, #72), an early filler (`SOPHON_EARLY_FILL`, #64) and calls after a spoken lead-in (`SOPHON_PROMISE_CALL`, #71); the switches are off by default.

- **Fade-in at the start of every synthesis** (`FADE_MS`, default 20 ms; `0` turns it off). The v2.0.3 talker often starts a clip with a
  click (GPU retest of the 40 sentences from #36, 3 runs: clicks 0 → 10 of 120 with the default voice, 17 → 23 with a cloned voice). A 20 ms
  raised-cosine fade on the first chunk of each synthesis removes them; no clip starts speaking within the first 30 ms, so no speech is lost.
  End to end through the engine (60 replies, v2.0.3): clicks 5 → 0, sounds before speech 6 → 2, first audio unchanged (median 0.08 s into the clip).
  `v2/tests/test_fade_in.py`.
- **Telephony audio, 8 kHz G.711.** `session.update` may ask for `audio/pcmu` or `audio/pcma` (legacy `g711_ulaw` / `g711_alaw`) for input,
  output or both, as phone clients and the τ-Voice benchmark client do. Input is decoded at 8 kHz; replies go out as 8 kHz G.711 instead of
  24 kHz pcm16. Before this the engine read G.711 bytes as pcm16, heard only noise and never answered. Codecs match the G.711 reference
  tables bit for bit (`v2/tests/test_g711.py`). Clients that don't ask for G.711 are unchanged.
- **OpenAI Realtime transcript events.** A session that sends the GA session shape (`session.type: "realtime"`) now gets an `item_id` on
  `response.output_audio.delta` / `.done` and `response.output_audio_transcript.delta` / `.done` with the spoken text (the same text as
  `response.output_text.delta`). OpenAI-style clients read what the agent said from the transcript events; without them the τ-Voice client
  played our audio but its simulated caller got no text, so it kept asking "are you still there?". `OAI_EVENTS=1` turns this on for every
  session. Other clients are unchanged (`v2/tests/test_oai_events.py`).
- **Tool arguments follow the tool's schema types.** The model writes `<parameter=zip>19122</parameter>`, which parsed as the number 19122; a
  parameter declared `"type": "string"` now gets `"19122"` (also inside string arrays). In τ-Voice retail every lookup by name and zip code
  failed this way ("User not found" even with the right name). `"True"` / `"false"` for a boolean parameter become booleans. `v2/tests/test_tool_args.py`.
- **Calls to tools the client did not declare stay inside the engine.** Policies often name tools the caller runs on their own phone
  (τ-Voice telecom: `check_network_status`, `toggle_airplane_mode`); the model called them and the client answered "Tool not found", which
  counts as an agent error. Now the thinker gets a local error telling it to walk the caller through the step instead.
- Chat completions: `message.audio` now carries `expires_at`, which the OpenAI schema requires; litellm and the openai SDK rejected replies without it.
- `extra_body.think_instructions` in `session.update`: the thinker can get its own system prompt (unset = the same as `instructions`, as before).
- `session.heartbeat` (a keep-alive some API gateways send) is accepted silently instead of answered with an `unknown_event` error.
- `FILL_HIST=0` / `FILL_ONCE=1` (both off by default): fillers the engine starts ("Let me…", "让我…") stay out of the history, and a filler is not
  repeated within a session. Live logs showed fillers copied into later replies ("Let me guess, Let me guess, Hold on…").
- `GW_VERSION` in the logs now names the next runtime version (v2.0.1 shipped with the development name).
- `BARE_DEFAULT=1` (off by default): a session without instructions gets no identity text, so who the model is comes from the weights. For the
  next speaker / thinker LoRAs, which learn the default identity and follow a character given in the system prompt.

## v2.0.3 (2026-12-16): v2 talker starts speaking on time again

Weights only; code and plugins are the same as v2.0.2.
- Changed files:
  - `talker/model.safetensors` in `Sophon-Realtime-v2-29B`, `-29B-4bit` and `-29B-MLX`;
  - `Sophon-TTS-Flash-{BF16,Q8_0,Q4_K_M}.gguf` and `mmproj-Sophon-TTS-Flash-F16.gguf` in `-29B-GGUF`.
- Tags `v2.0.3` on all four repos on Hugging Face and ModelScope.

- **Fixes the known issue of v2.0.2.** The v2.0.2 talker left about 0.3 s of near-silence before the first word.
- **Cause.** The base-model replay data in the v2.0.2 fine-tune (speech generated by the base talker) opens with 0.24–0.42 s (median) of quiet noise before the voice starts. The talker learned to do the same.
- **Fix.** The leading quiet frames are trimmed from every replay sample, keeping about 0.08 s before the first word, and the talker is retrained with the same recipe.
- **Results** (same tests as v2.0.2):

  | | v2.0.0 | v2.0.2 | v2.0.3 |
  |---|---|---|---|
  | Silence before the first word, median, 180 short replies | 0.18 s | 0.44 s | 0.16 s |
  | Silence before the first word, median, 50 multi-sentence replies | 0.15 s | 0.49 s | 0.16 s |
  | Silence after the last word > 2 s / > 1 s, 180 short replies | 8 / 46 | 0 / 2 | 0 / 1 |
  | Longest silence after the last word | 13.2 s | 1.1 s | 1.1 s |
  | Multi-sentence replies, word error rate | 2.6% | 2.5% | 2.3% |
  | Long replies complete (#24 set) | 37/40 | 39/40 | 39/40 |
  | Short replies, word error rate en / de / zh | 5.3 / 3.6 / 13.1% | 5.9 / 1.6 / 10.5% | 6.0 / 2.4 / 12.7% |
  | Full 29B package: Big Bench Audio 200 (text judged) | 96.5 | 96.0 | 96.5 |
  | Full 29B package: spoken answers vs text, word error rate | 13.5% | 6.5% | 5.9% |
  | Full 29B package: Full-Duplex-Bench v1.0 | 98.3 | 98.0 | 97.8 |
  | Turn-taking latency, median | 2.54 s | 2.90 s | 2.52 s |
  | Interruption latency, median | 2.31 s | 2.66 s | 2.52 s |

  - Speaker similarity to v2.0.0: 0.975 / 0.971 / 0.959 (en / de / zh).
  - The v2.0.3 package run used a different GPU from the other two.
- **Known issue.** The `[breath]` tag fires less often:

  | `[breath]` tag hit rate, zh / en | |
  |---|---|
  | v2.0.0 | 0.82 / 0.60 |
  | v2.0.2 | 0.79 / 0.65 |
  | v2.0.3 | 0.68 / 0.50 |

  `[cough]` is as in v2.0.0, `[sigh]` as in v2.0.2, and there are no false laughs.
- **Re-test by the training team** (full 29B package, unified runtime, release configuration, Big Bench Audio 200): silence before the first word, median 0.16 s; no empty replies; spoken answers match the text. Text-judged score 95.0 against 97.0 for the same configuration on 12-15; all ten wrong answers are reasoning errors, none from the voice.
- **Internal talker ids.** v2.0.0 = r15, v2.0.2 = r22b, v2.0.3 = r24b.
- **sha256:**
  - 29B `52d627d7bdbd…`
  - 4bit `2d4d894f4efb…`
  - MLX `ef606ba9ecd7…`
  - BF16 `770717e2523f…`
  - Q8_0 `09d19270c220…`
  - Q4_K_M `54e7b13852c0…`
  - mmproj `32e4d60dc347…`

## v2.0.2 (2026-12-15): v2 talker that ends short replies cleanly

Weights. Tags `v2.0.2` on all four v2 repos on Hugging Face and ModelScope; `v2.0.0` marks the launch files.

- The retrained talker and the plugin change described under "v2 talker update" below, together with the open package update of
  2026-12-09 (tools, vision, voice cloning, half duplex, Live fixes), which had no version number until now.
- Known issue: the new talker starts speaking about 0.3 s later than the launch talker (quiet frames before the first word).
  A fix is being trained; until then, `revision="v2.0.0"` gives the launch talker.
- The v2.0.1 runtime is not in the Hugging Face / ModelScope packages yet; they still ship their own gateway.

## v2.0.1 (2026-12-15): v2 runtime in one place

Code only, no new weights. The v2 runtime (`v2/`) and the Live gateway (`live/`) now live in this repository; deployments and the
open packages take them from this tag.

- **One engine** (`v2/engine/gateway.py`) for every v2 deployment, with turn-taking as a separate state machine (`v2/core/turn.py`).
  With every new switch off it makes the same turn-taking decisions as before (800 synthetic sessions, 0 differences).
- **Engine features gathered in**: client tools with progress results and the OpenAI Realtime events (`response.function_call_arguments.done`,
  `function_call_output` items), verbatim `session.say`, `session.note`, `/v1/chat/completions` with tools and pictures; a bad event gets an
  error and the session stays open; a tool call is no longer lost when the user cuts the reply.
- **New switches, off by default**: `SIDE_GATE` (with `TURN_QV=3`): backchannels and side talk over a reply neither stop it nor get answered,
  and a reply they cut goes on; `META_CUT`; `PAD_MAX`. Replay of 110 real sessions with `SIDE_GATE=1 SIDE_IDLE=0`: score 69.1 vs 65.9.
- **Live**: one gateway instead of three copies; the v2 adapter takes progress results, cancels in the engine, and passes says and notes.
- Checks: Big Bench Audio 200 (two rounds) within run-to-run spread of the previous engine; open-package protocol check 31/32; Live check 7/7.

## v2 talker update (in v2.0.2): no long silence after short replies

All four v2 repos on Hugging Face and ModelScope: `Sophon-Realtime-v2-29B`, `-29B-4bit`, `-29B-MLX`, `-29B-GGUF`.

- **Short replies end cleanly** ([#36](https://github.com/adventists-ai/sophon-realtime/issues/36), thanks @brandonulrich for the clips and the measuring script). The talker sometimes kept running for seconds after the last word, mostly on short English and German replies.
- **Cause: our own talker fine-tune.** The sound-tag data were mostly short clips. The #24 fix for long replies stopped those short clips from teaching where speech ends. Our base-model replay was Chinese only, and the training script did not shuffle, so the last stage saw only short tagged clips. Short non-Chinese replies never learned where to stop.
- **Fix: retrained from the base talker.** Shuffled data, a re-balanced length mix (new 8–40 s samples) and base-model replay in 10 languages. The model now ends replies on its own; no extra stopping rule in the engines.
- **Results.** Short replies: 180 clips (60 sentences × 3: English and German from #36, plus Chinese). Multi-sentence replies: 50 spoken Big Bench Audio answers, streamed the way the gateway streams them.

  | | Old talker | New talker |
  |---|---|---|
  | Short replies, full precision: silence after the last word > 2 s / > 1 s | 8 / 46 | 0 / 2 |
  | Short replies, full precision: longest | 13.2 s | 1.1 s |
  | Short replies, 4-bit: > 2 s / > 1 s | 2 / 32 | 0 / 2 |
  | Short replies, 4-bit: longest | 7.2 s | 1.1 s |
  | Multi-sentence replies, word error rate: full precision / 4-bit | 2.6% / 4.0% | 2.5% / 1.9% |
  | Long replies complete (#24 set) | 37/40 | 39/40 |

  Other measurements:
  - Word error rate on the short set: English 5.9% (was 5.3%), German 1.6% (was 3.6%), Chinese 10.5% (was 13.1%).
  - Same voice: speaker similarity 0.96–0.97, against 0.96–0.98 for the old talker re-run against itself.
  - Sound tags: no false laughs on plain English (was 12%); coughs and sighs come out more often.
- **Changed files** (same format, drop-in):
  - `talker/model.safetensors` in 29B, 4bit and MLX;
  - `plugins/sophon_stream_tts.py` in 29B and 4bit;
  - `Sophon-TTS-Flash-{BF16,Q8_0,Q4_K_M}.gguf` and `mmproj-Sophon-TTS-Flash-F16.gguf` in GGUF.

  Re-download them; nothing else changed.
- **Plugin change.** The runaway cap (the hard stop for a talker that never ends) now counts text tokens instead of characters. It was about 4× too loose.
- **A silence guard was online for a few hours on 2026-12-15 and has been removed.** For a few hours on 2026-12-15, `plugins/sophon_stream_tts.py` and the MLX `charstream.py` carried that guard, and one early version of it could drop sentences from long replies. If you downloaded either file that day, download it again. The current files:
  - `plugins/sophon_stream_tts.py`: sha256 `8a863719ec7d…`;
  - `charstream.py`: sha256 `e8fc76f67339…`, the same file as before the update.
- Still open: the sounds *before* speech (start clicks, inhales) from #36.

## v2 open package update (in v2.0.2, 2026-12-09)

Hugging Face and ModelScope, `Sophon-Realtime-v2-29B` and `Sophon-Realtime-v2-29B-4bit`:

- **Tool calling** in the v2 gateway: OpenAI Realtime function calling (`tools` in `session.update`, `function_call_output` back) and `tools` in `/v1/chat/completions`. With tools declared nothing is spoken until the model has decided; a call gets one short spoken line, and the answer is written from the result as a new response (before, the reply could start before the result arrived and ignore it). Full-Duplex-Bench v3, rule-only scoring: 42% vs 38% for the launch gateway.
- **Live mode**: `bash serve.sh --live` starts the Live gateway (`live/`) on port P+3: GPT-Live at `/v1/live/sessions`, OpenAI Realtime at `/v1/realtime` for LiveKit and Pipecat.
- **Vision** (pictures, camera frames) and **zero-shot voice cloning** (`voices/clone_<name>.wav`).
- **Half duplex and typed text** (`turn_detection: null`, `input_audio_buffer.commit`, `conversation.item.create`, `response.create` / `response.cancel`) and `POST /v1/chat/completions`.
- The vision files live in `vision/`; `serve.sh` lays them over `thinker/`, which stays the speech-only model (scripts that read `thinker/` work as before). `--no-vision` starts without pictures.
- Needs `duplexjev-vllm==0.6.0`.
- GGUF and MLX builds: typed text and voice cloning; no tools, Live mode or vision.
- `live/` in this repository: `--engine-type v2` (or `SOPHON_LIVE_ENGINE=v2`) runs this Live gateway in front of a v2 package. Without it the gateway treated v2 as a v1 engine and tool calls never reached the client.

## v2.0.0 (2026-12-08): Sophon-Realtime v2

A new generation, released alongside the v1 family (v1 code and weights are unchanged).

- **Weights (Apache-2.0)**, on Hugging Face and ModelScope:
  - `Sophon-Realtime-v2-29B`: full precision, one 80 GB GPU;
  - `Sophon-Realtime-v2-29B-4bit`: one 32 GB GPU;
  - `Sophon-Realtime-v2-29B-MLX`: Apple-silicon Mac, about 23 GB.
- **Thinks while it talks**: it starts speaking about half a second after you stop while a parallel thinking stream keeps reasoning; the thinking stream can be streamed to clients (`thought_events`).
- **Results** (self-measured, method in the model card): Big Bench Audio 97.3; paralinguistics 51.5 on 11 public datasets (DuplexJev v2.0); Full-Duplex-Bench v1.0 93.8; Full-Duplex-Bench v3 tool calling Pass@1 49%.
- **In the Space and the API today**: vision (pictures and camera), zero-shot voice cloning, tool calling, Live mode and characters. These come to the open package in this week's update.
- README: the front page is now about v2; the v1 family is kept below, folded.

## Unreleased (2026-12-02): Flash talker update

- **Flash: long replies no longer stop early** ([#24](https://github.com/adventists-ai/sophon-realtime/issues/24)). The talker weights `talker/model.safetensors` are replaced with a retrained version in every Flash repo on Hugging Face and ModelScope: 32B-Flash, 32B-Flash-BF16, 32B-Flash-4bit, 32B-Flash-4bit-MLX, 4B-Flash and 4B-Flash-MLX (new sha256 `4058a6b5f8a1…`). The old talker tended to end a reply at a sentence break after 10–15 s of speech, most often with the default `chelsie` voice; the new one reads the whole reply. Same file format, no code change: download `talker/model.safetensors` again and restart. Very long replies (over two minutes) can still miss the last sentence now and then.

## Unreleased (2026-11-30)

- LiveKit and Pipecat guide with measurements, both protocols (Realtime and GPT-Live): `docs/frameworks.md`, `docs/frameworks_CN.md`.
- New `integrations/livekit-plugins-sophon` (PyPI `livekit-plugins-sophon` 0.1.0): `sophon.RealtimeModel` and `sophon.LiveModel`.
- `live/bench/frameworks/`: the latency and function-call scripts behind the guide.
- `live/examples/livekit_agent.py` uses the plugin; examples tested with livekit-agents 1.9.0 and pipecat-ai 1.17.0.

## Unreleased

- **Fine-tuning the 4B builds** ([#25](https://github.com/adventists-ai/sophon-realtime/issues/25)). The 4B tag LoRA is now published in Sophon-Realtime-4B-Tag under `adapters/tag` (Hugging Face and ModelScope). New `finetune/sophon_swift/merge.py` merges a fine-tuned LoRA into the 4B base on CPU, since the 4B servers do not attach a LoRA at run time. See section 7 of the [fine-tuning guide](finetune/README.md).
- **Flash: `MODEL_DIR` was ignored.** `flash/start.sh` read it to pick the 4B config but always served `./model`. It now serves `MODEL_DIR`, like Tag and E2E.

## 1.6.3 (2026-11-26): the 4B builds hear the whole clip

- **4B Tag, Flash and E2E dropped the last few percent of every audio chunk** before the brain heard it. The 4B brain was trained with the audio encoder's full output length (its config says `"audio_full_length": true`), but the installers pinned `duplexjev-vllm` 0.3.0, which ignores that setting and cuts each 30 s chunk to 12.5 tokens per second instead of 13. The installers now pin `duplexjev-vllm` 0.4.0, which reads the setting. The 32B builds do not use it and are unchanged.
- Measured on one H100, 4B Tag, same plugin code, only `duplexjev-vllm` changed: Full-Duplex-Bench v1.0 four-task average 90.2 → 91.2 (pause handling and back-channels slightly better, turn-taking 0.07 s faster). The brain's turn decisions now match the vLLM-Omni in-tree implementation (vllm-project/vllm-omni#11149) on the same audio.
- Existing installs: `uv pip install duplexjev-vllm==0.4.0` in the build's `.venv`, then restart. The `sophon-realtime` package on PyPI is updated to 1.6.3 with the same code and pins 0.4.0: `pip install -U "sophon-realtime[trt]"`.

## 1.6.2 (2026-11-23): say always finishes, and works before the caller speaks

- **A `say` could stop before the end of the sentence** ([#22](https://github.com/adventists-ai/sophon-realtime/issues/22)). Its token limit was the sentence's normal tokenization plus 16. Constrained decoding may spell the same words with more, shorter tokens, so a long read-back on the 4B stopped at its limit mid-sentence. The limit is now the sentence's length in UTF-8 bytes plus 8. Every token spells at least one byte, so the sentence always fits.
- When a `say` stops early (cut by the caller, or any other reason), the history and the log keep the words actually spoken, not the requested sentence. The log also says why it stopped.
- **A `say` sent before the caller had spoken did nothing.** An example is a recording notice right at the start of a call. The engine only learned a session's tool-bridge key with its first reply or turn question, and the bridge opened only then. The bridge now opens when the engine starts. A `say` for a session that has not registered yet is queued, and unregistered sessions are asked to register (one throwaway turn question).
- Verified on Flash 4B (the reporter's setup) through the Live gateway: 8 long read-backs (names, numbers, addresses, a Chinese one) × 3 rounds, all spoken to the end. The first `say` of each session was sent before any speech.
- The plugins carry 1.6.2; the Live gateway did not change.

## 1.6.1 (2026-11-22): say waits for the current reply

- **`say` no longer cuts a reply that is still being spoken.** It now waits until the current reply has been generated and played (and the caller is silent). On E2E, whose replies take longer to generate, a `say` sent right after a tool answer used to cut that answer.
- **`"interruptible": false` holds the caller's audio until the sentence has been played**, not just generated. The server generates speech faster than real time, so releasing the audio at the end of generation let the caller barge in during playback.
- Verified on E2E, Flash and Tag: a `say` sent right after a long answer comes after it, and the answer is no longer cut. A non-interruptible `say` plays to the end while the caller talks over it, and the caller is answered right after. An interruptible one is cut when the caller talks.
- The plugins and the Live gateway carry 1.6.1.

## 1.6.0 (2026-11-22): speak a given sentence, change instructions mid-call

- **New: `say` on the OpenAI Realtime face** ([#15](https://github.com/adventists-ai/sophon-realtime/issues/15)). `response.create` with `{"response": {"say": "..."}}` speaks exactly that text in the session voice as the next reply, streams it like any reply and keeps it in the conversation history; `"interruptible": false` holds the caller's audio back until it has been spoken. The thinker is constrained to write exactly that text, so the speech stage, voice and sound handling are the normal ones. Lets agent frameworks implement `say()` (recording notices, read-backs, confirmations). Gateways and other clients can also call the tool bridge directly: `POST /bridge/<key>/say {"text": ...}`. See [live/README.md](live/README.md#openai-realtime-face-livekit-and-pipecat).
- **Fix: `session.update` during a call was silently refused** ([#17](https://github.com/adventists-ai/sophon-realtime/issues/17)). After the model's first audio, vLLM-Omni 0.30 refused every update that carried a voice (the Live gateway resent its whole session, voice included) and also refused new instructions, while the gateway still answered `session.updated`, so a call kept its first instructions and tools. Now the gateway sends only instructions and tools and reports a refusal as an `error`; the plugins never lock instructions (every reply's prompt is rebuilt from the current session) and ignore a voice equal to the current one. Changing the voice after audio has started is still refused.
- Verified on one H100 with Flash 32B and Tag 32B through the Live gateway: a tool added by `session.update` after the first reply is called (the reporter saw it called in 0 of 3 tries before); `say` is spoken verbatim, both interruptible and not. The E2E plugin has the same change but was not run.
- The Flash / Tag / E2E plugins and the Live gateway carry 1.6.0; restart the engine and the gateway after updating. Weights did not change. `sophon-realtime` on PyPI stays at 1.3.0.

## 1.5.0 (2026-11-18): 4B on a 24 GB GPU and on 16 GB Macs

- **New weights: [Sophon-Realtime-4B-Tag-W4](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Tag-W4)**, Tag-4B with the brain's language model in 4 bits (GPTQ W4A16, int4 symmetric, group 128, calibrated on half spoken, half written conversations; audio encoder, projector, embeddings, speech model and voices unchanged), for **one 24 GB GPU** (about 21 GB; the bf16 build needs 32 GB). Against the bf16 build with the same scripts: CMMLU / MMLU-Pro 69.5 / 42.7 (bf16: 71.3 / 44.3, 600 questions each), sound tags valid 99.3% (100%), speech error rate of the spoken reply zh / en 3.2% / 0.7% (3.1% / 1.9%), first audio for 2 users 0.28–0.38 s (0.29–0.38 s). Install with `SIZE=4B-W4 bash install.sh` in `tag/`; `start.sh` sees the 4-bit 4B thinker and picks the new `config/sophon_realtime_tag_4b_w4.yaml` (4 conversations).
- **New weights: [Sophon-Realtime-4B-Flash-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX)**, the Mac build of Flash-4B (brain's language model in 8 bits via mlx-lm), for **Apple silicon Macs with 16 GB** (about 11 GB while talking). It starts speaking 0.3–0.5 s after you stop on an M4 Max (32B Mac build: 0.9–1.1 s). Install with `SIZE=4B bash mac/install.sh` (into `~/sophon-mac/models-4b`, command `sophon-4b`; the 32B install is untouched).
- Mac engine: the turn question is now chosen per model by `turn_question` in the weights' `config.json`. The 32B build keeps its short two-option question; the 4B build uses the server's four-option question in its own prompt, because 4B answers the short one poorly (Smart Turn v3.2 sample, 300 clips per language: 90.0 / 89.7% en / zh, against 72.3 / 74.0% with the short question; 32B Mac build on the same sample 91.7 / 92.7%). `mac/convert.py` also builds the 4B layout from the CUDA repo (`--bits`, default 8); `mac/mlx_ear.py` supports `audio_full_length` checkpoints.
- Both were measured with memory held to the target (an H100 with the 24 GB config's budget; an M4 Max with MLX capped at 10.5 GB), not yet on a physical 24 GB card or 16 GB Mac. Reports are welcome.
- Not in this release: Flash-4B and E2E-4B in 4 bits. Flash's speech model alone needs about 4.2 GB, so a 4-bit Flash-4B would still need about 15.5 GB, too close to a 16 GB card; E2E-4B would need about 25 GB.
- All parts carry 1.5.0. The new weight repositories are tagged `v1.5.0`; the existing weights did not change. `sophon-realtime` on PyPI stays at 1.3.0.

## 1.4.1 (2026-11-18): longer idle timeout for realtime sessions

- **Realtime sessions are no longer cut off after 60 s of continuous speech on Flash.** vLLM-Omni 0.30 restarts a session's idle timer on model output, model appends, heartbeats and playback acks, but not on incoming audio. So when the user kept talking without a reply (a long monologue, dictation, a listen-only mode), the session closed after `idle_ttl_s`: 60 s on Flash, 300 s on Tag and E2E. Reported in [#10](https://github.com/adventists-ai/sophon-realtime/issues/10); the root fix belongs in vLLM-Omni and has been reported there.
- Until then, the default `idle_ttl_s` is now 600 s for the one-GPU configs of all three builds (was 60 s for Flash, 300 s for Tag and E2E) and 300 s for the small-GPU configs (4B builds and Flash-4bit, which keep 8 session slots; was 60 s for Flash). A session whose client disappears without closing keeps its slot until this timeout, which is why the small-GPU configs stay shorter. Set `idle_ttl_s` in your config to change it (`null` turns idle expiry off).
- **New weights: [Sophon-Realtime-32B-Flash-BF16](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Flash-BF16)** ([ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Flash-BF16)), tagged `v1.4.1`: the unquantized BF16 thinker that Flash's FP8 thinker was quantized from, with the same talker and voices, for hardware without FP8 support (asked for in [#7](https://github.com/adventists-ai/sophon-realtime/pull/7) / [#9](https://github.com/adventists-ai/sophon-realtime/pull/9) for Ascend). It needs about 64 GB for the thinker, so two devices with tensor parallelism; see [flash/README.md](flash/README.md#bf16-thinker-no-fp8-support).
- All parts carry 1.4.1. The other weight repositories did not change and get no new tag. PyPI stays at 1.3.0.

## 1.4.0 (2026-11-16): Sophon-Realtime 4B

- **New weights: the three builds with a 4B brain**, for one consumer GPU: [Sophon-Realtime-4B-Tag](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Tag), [-4B-Flash](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash) and [-4B-E2E](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E) (also on ModelScope), tagged `v1.4.0`. The brain is DuplexJev-4B-Para with a tag-writing adapter merged in (bf16, speech only, no vision); the speech stages and voices are the 32B builds' files, unchanged.
- Measured on one RTX PRO 6000 held to the memory of the target card: Flash-4B fits one 24 GB GPU (about 21 GB), Tag-4B and E2E-4B one 32 GB GPU (about 27 and 31 GB). Full-Duplex-Bench v1.0 (4-task avg): Tag 94.3, E2E 92.3, Flash 87.7 (32B: 94.0). VoiceBench 62.4 (32B: 82.8), Big Bench Audio 44.3% (32B: 81.8%): the 4B brain keeps the conversation skills but knows and reasons much less. First audio for one user: Flash 0.21 s, E2E 0.31 s, Tag 0.40 s. Sound tags on held-out conversations: 0.36 of replies, the same as the reference data.
- Install: `SIZE=4B bash install.sh` in `tag/` or `e2e/`; for Flash, `bash install.sh` and download `AdventistsAI/Sophon-Realtime-4B-Flash` into `./model`. `start.sh` recognises a 4B thinker and picks the new `config/sophon_realtime_<build>_4b.yaml` (8 conversations; `CONFIG=` still overrides).
- To fit the smaller cards, two new settings (defaults unchanged for 32B): Tag's TensorRT flow profile is built for batches up to 8 instead of 16 with a 4B model (`SOPHON_FLOW_MAXB`), and E2E's adapter and vocoder graphs are captured for batches up to 8 (`SOPHON_E2E_DEC_MAXB`, new in `e2e/plugin/sophon_realtime/bridge220.py`; larger batches run in chunks or without a graph). E2E-4B also uses 8 talker slots.
- All parts carry 1.4.0. The 32B weights did not change and get no new tag. `sophon-realtime` on PyPI stays at 1.3.0 (the Tag plugin's code is unchanged apart from the version).

## 1.3.0 (2026-11-14): voice cloning in E2E

- **E2E now clones voices, like Tag and Flash.** Put a 5–12 s clip of one speaker in `e2e/model/voices/<name>.wav` (or `.flac`) and use `"voice": "<name>"` in `/v1/chat/completions` or `/v1/realtime`; no fine-tuning, no restart ([how](e2e/README.md#zero-shot-voice-cloning-new-in-130)). The decoder takes the clip as its reference prompt: its speech tokens, mel frames and speaker embedding, computed with the same recipe as Tag's voice files. The prompt has the same length as the built-in one, so the decoder runs exactly as before; first audio is unchanged. A clip that is too short or cannot be read falls back to the built-in voice.
- The clip is prepared with two small models from the Tag release (`speech_tokenizer_v3.onnx`, `campplus.onnx`, about 1 GB): `e2e/install.sh` downloads them to `model/clone_frontend/talker/` (`SKIP_CLONE=1` skips this; `SOPHON_CLONE_FRONTEND` points at a copy you already have). New file `e2e/plugin/sophon_realtime/clone.py`; the E2E plugin now depends on `onnxruntime`. If you installed E2E earlier: `git pull`, then `bash install.sh` again (it keeps the downloaded weights and only adds the two files).
- **Mac fix (2026-11-14): no crash at start-up with Bluetooth, AirPlay or HDMI audio.** WebRTC's echo canceller accepts a speaker-to-microphone delay of at most 500 ms; outputs with more (Bluetooth headphones or speakers, AirPlay, a TV or monitor over HDMI) made `live.py` stop with `RuntimeError: ... Failed to set stream delay` right after "Ready". The echo reference is now delayed by the part above 500 ms, so cancellation stays lined up, and the delay setting can no longer stop the program (`mac/aec.py`). Checked with simulated echo at 40, 500, 599, 1200 and 2000 ms. With headphones, `--no-aec` is still the best choice. If you installed the Mac build earlier: `git pull`, then `bash mac/install.sh` again (it keeps the downloaded model).
- Only the E2E vLLM-Omni build (`e2e/`) changed. The own engine (`scripts/`) still uses the built-in voice.
- **Only clone your own voice or a voice you have permission to use. Do not use it to impersonate or deceive anyone.**
- All parts carry 1.3.0. No weight files changed (Tag and Flash weights as in 1.1.0, E2E as in 1.1.4, Flash-4bit as in 1.1.6), so the weight repositories get no new tag. `sophon-realtime` on PyPI 1.3.0 has no code change.

## 1.2.0 (2026-11-13): long replies are spoken to the end in every build

- **New: Sophon-Realtime on Mac ([`mac/`](mac/README.md), added on 2026-11-13 after the first 1.2.0 tag).** Flash-4bit runs locally on Apple silicon with MLX: our own audio tower hears the user, the model decides turns, writes the reply and speaks it, with barge-in, back-channel resume and WebRTC echo cancellation; one command installs it (`bash mac/install.sh`). New weight repository [Sophon-Realtime-32B-Flash-4bit-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Flash-4bit-MLX) ([ModelScope](https://modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Flash-4bit-MLX)): the Flash-4bit weights repacked losslessly (bit-identical values), tagged `v1.2.0`. To process the user's audio only once, the turn question is asked inside the reply's own context, with a shorter two-option question (Smart Turn, 400 clips per language: English 90.5% / AUC 0.960, Chinese 94.3% / 0.977; the server's question 92.5% / 0.975 and 94.0% / 0.983). On an M4 Max (36 GB) it starts speaking 0.9–1.1 s after the user stops when it is sure the user has finished (up to about 2.5 s otherwise), and stops within about 0.15 s when interrupted. Tested with real-time simulated audio input; live microphone reports welcome in [issue #1](https://github.com/adventists-ai/sophon-realtime/issues/1).
- **Mac fix (2026-11-13): no more repeated or skipped words.** On the Mac the talker could take text faster than the thinker wrote it; whenever it ran out mid-sentence it was fed padding, and then repeated words ("bed bed", "helps helps"), misread or skipped parts of a sentence, or ended a reply early. The talker now waits for the next word instead (`mac/engine.py`). Checked with speech recognition against the reply text on an M4 Max: replies are now read word for word; latency is unchanged (about 1 s after the user stops), and generation stays faster than real time. If you installed the Mac build earlier, run `git pull` and then `bash mac/install.sh` again; it updates the app and keeps the downloaded model. The server builds are not affected: their thinker always stays far ahead of the talker.
- **Mac fix (2026-11-13): no error after a back-channel or a late barge-in.** The Mac engine compared conversation-history entries by value; the entries hold audio arrays, so continuing a reply after "mm-hmm", or cutting in after a reply had finished generating, could raise an error and leave the history out of date. Entries are now compared by identity (`mac/engine.py`).
- **Tag, Flash and E2E speak a reply to its end, however long it is.** There is no limit on the length of speech any more; a reply is as long as its text (the client's `max_tokens` / `max_response_output_tokens`). Before, speech stopped or was cut off long before the text ended: Flash after about 160 s, E2E after 2 to 2.5 minutes, and Tag spoke long replies as a chain of separate requests.
- How: the talker speaks a long reply in segments of about 25–40 s, each ending at a sentence end; at the end of a segment the same request starts again from its prompt on the rest of the text, so the talker never works with more than one segment of speech in its context (its accuracy drops beyond about a minute of continuous speech). The thinker, the request, the voice and the audio stream to the client stay the same; listening to Tag samples we heard no seams. All three builds use the same rule (`segreg.py` in each plugin; `SOPHON_SEG_SEEK_S` / `SOPHON_SEG_FORCE_S` change the segment length).
- Measured on one H100 from a fresh clone of this release (the vLLM-Omni builds) and the `sophon-realtime` package (Tag): two Chinese and two English requests for a very long answer, plus a cloned voice on Tag and Flash, all spoken to the last sentence: Tag 224–718 s, E2E 359–849 s, Flash 258–506 s. 16 concurrent long replies (the protocol from [HF discussion #1](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Tag/discussions/1), two batches, then a fresh session and a restart): no server errors in any build. Tool calls, barge-in and short replies are unchanged (first audio for one user about 0.2 s Flash, 0.3 s E2E; 16 users arriving within 10 s 0.28 s Flash, 0.34 s E2E).
- Known issue (Flash): in about two of five replies longer than 4 minutes (8 of 19 in our runs), the last sentence or paragraph is not spoken; the text is complete. The missing part often follows a markdown separator, quote or list. Tag and E2E do not show this. We are working on it.
- Fix (E2E): the audio of a reply stopped after 300 s while the text went on (the vocoder's noise table holds 300 s; it now wraps around). Also the decoder stage's `max_tokens` was 2048, which also ended a reply at about 300 s.
- Fix (Flash): the first reply after a start took about 10 s to its first audio (a tokenizer was loaded on the first reply; it now loads at start-up).
- Tag: audio chunks of 10, 10, 20, 40 … speech tokens (was 10, 20, 40 …; `codec_stream_hold_chunks: 2`). A doubled second chunk often arrived after the first one (0.24 s of audio) had already played, so most replies paused once near their start. On an H100 with 16 users the pauses right after the first chunk drop from 32 to 11 in 64 replies; first audio rises by about 0.05 s with 4 users and 0.08 s with 16 (no change for one user).
- E2E vLLM-Omni build: the plugin now shares Tag's request handling (the tool follow-up fix from Tag, no 135 s speech limit). The own engine (`scripts/`) is unchanged: it already speaks sentence by sentence, and its gateway still ends a reply at `--reply-max-tokens` (1000 by default, about 4.6 minutes).
- All parts carry 1.2.0, and every weight repository (Tag, Flash, E2E, Flash-4bit, on Hugging Face and ModelScope) is tagged `v1.2.0`. No weight files changed (Tag and Flash weights as in 1.1.0, E2E as in 1.1.4, Flash-4bit as in 1.1.6). Flash-4bit runs on the same Flash code and was re-checked with it (two long replies at once: 435 s and 568 s, with the 32 GB settings).

## 1.1.6 (2026-11-13): Flash-4bit for 32 GB GPUs; Flash turns CUDA MPS on by default

- **New build: [Sophon-Realtime-32B-Flash-4bit](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Flash-4bit)** ([ModelScope](https://modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Flash-4bit)). Flash with its thinker compressed to 4-bit weights; the same code, APIs, voices and voice cloning. It uses about 30 GB of GPU memory (Flash: about 55 GB) and is meant for one or two conversations at a time. Start it with `CONFIG=sophon_realtime_flash_32g.yaml bash start.sh` (new file `flash/config/sophon_realtime_flash_32g.yaml`: 4096 tokens of context, image input off).
- Measured against Flash with the same scripts on one H100: CMMLU 85.5 vs 87.1 and MMLU-Pro 57.1 vs 58.4 (2000 questions each; the drop is statistically significant), tag writing 13.0% vs 14.2% of replies, median speech error rate 1.6% vs 0.8% (Chinese) and 0% vs 0% (English), turn-taking unchanged. First audio 0.24 s for one conversation; two simultaneous long replies start in 0.29–0.32 s and never fall behind. `/v1/realtime` answers in about 0.6 s after the user stops (Flash: 0.5 s) because the 32 GB config keeps a small cache.
- On an RTX PRO 6000 Blackwell (the generation of the RTX 5090) with a 32 GB budget: 30.5 GB in use, one conversation starts in 0.27–0.41 s and never stalls; two simultaneous long replies fall 0.3–0.75 s behind at the start. **Not yet run on an actual RTX 5090.** 24 GB GPUs are not enough.
- **Flash: `start.sh` now turns CUDA MPS on by default**, like Tag and E2E (`MPS=0` turns it off). Without MPS the three stages take turns on the GPU; with it they run at the same time. Measured with the full-size Flash and long replies that start in the same second: on an RTX PRO 6000, 2 streams fell 1.8–1.95 s behind without MPS and 0.4–0.8 s with it; on an H100, 16 streams fell 0.46–0.85 s behind without MPS and 0.13–0.29 s with it.
- **Hardware note for Flash on RTX PRO 6000 / RTX 50 series:** this GPU generation has much less headroom for Flash than the H100 class. Short replies that arrive spread out are fine at 16 streams, but long replies that start together already stall at 2–4 streams, with or without the 4-bit thinker. The per-GPU numbers on the Flash card are for the H100 class.
- All parts carry 1.1.6. Tag, Flash and E2E weights are unchanged (Tag and Flash at 1.1.0, E2E at 1.1.4); the new Flash-4bit repository is tagged `v1.1.6`. `sophon-realtime` on PyPI 1.1.6 has no code change.

## 1.1.5 (2026-11-12): faster restarts, READY means ready, one version number everywhere

- Fix (Tag, Flash, E2E; `sophon-realtime serve`): every start could spend several extra minutes compiling kernels again. vLLM keeps its compiled kernels in `~/.cache/flashinfer`, one cache for all vLLM installs of a user, and installs with different paths overwrite each other's build there, so with more than one install on a machine (for example `tag/` and `flash/`, or two virtual environments) each start rebuilt them. The start scripts now keep the cache inside the install directory (`FLASHINFER_WORKSPACE_BASE`; `sophon-realtime serve` keeps it in the virtual environment). Measured with the E2E vLLM-Omni build on a machine with several installs: every start 12 min before, about 6 min for the first start and 4.5 min afterwards now. The 1.1.4 E2E scripts already had this.
- Fix (Tag, Flash, E2E start scripts): `start.sh` printed READY while the server was still warming itself up in the background (a throwaway realtime session of about 20 s), so a request sent right after READY could take 8–12 s to its first audio. `start.sh` now waits for that warm-up to finish before it prints READY. `sophon-realtime serve` has no READY message: give it about 30 s after it starts answering.
- All parts now carry the same version, 1.1.5: the Tag, Flash and E2E plugins, the own engine and `sophon-realtime` on PyPI (they were at 1.1.2, 1.1.3 or 1.1.4).
- No weight changes: Tag and Flash weights stay at 1.1.0, E2E at 1.1.4.

## 1.1.4 (2026-11-12): E2E on vLLM-Omni

- **E2E can now be served as one vLLM-Omni model** ([`e2e/`](e2e/README.md)), with the same `install.sh` / `start.sh`, the same `/v1/realtime` and `/v1/chat/completions` APIs and the same client as Tag and Flash. The talker and the decoder are the engine from 1.1.3, wrapped as two vLLM-Omni stages; the talker output is bit-identical to the own engine's. The own engine (`scripts/`, [docs/deploy.md](docs/deploy.md)) stays and is still a little faster.
- Measured on one H100 from the release package (spoken question in, spoken answer out, users arriving within 10 s): first audio about 0.35 s for one user (own engine: 0.25 s); 16 users 0.58–0.65 s median / 0.71–0.87 s P90 with 0–2 replies more than 0.3 s behind playback (own engine: 0.44 / 0.56 s, none); 16 users × 5 turns 0.64 / 0.84–0.91 s. `/v1/realtime`: about 0.45 s from the end of speech to the first voice. Replies of 80–128 s of speech play to the end; one reply is spoken for at most about 2 to 2.5 minutes and then ends at a sentence end (the talker stays accurate up to about 150 s of continuous speech). Cancelled requests free their slot at once.
- **Hardware note for E2E:** the numbers are for the H100 class. On an RTX PRO 6000 (Blackwell, 96 GB) the vLLM-Omni build installs and runs, but one GPU keeps up with about 4–8 concurrent users: the voice stages run about 2× slower there. The own engine uses the same voice stages; we have not measured it on that card. Tag and Flash reach 16 users on the same card.
- In the vLLM-Omni build the vocoder graphs are captured with cuDNN choosing the convolution algorithms by timing (at start-up only). On RTX PRO 6000 this makes the vocoder about 4× faster; on H100 it changes little. `SOPHON_E2E_CUDNN_BENCHMARK=0` turns it off.
- E2E weights on Hugging Face and ModelScope (tag `v1.1.4`): added `thinker/` (the thinker with the reply LoRA merged in, FP8, about 36 GB; the same files as in the Tag repository), `config.json` and `talker220/config.json` for the vLLM-Omni deployment. Nothing else changed. `scripts/install.sh` now skips `thinker/`, so the own-engine download keeps its size.
- Tag, Flash and Live are unchanged; `sophon-realtime` on PyPI stays at 1.1.2.

## 1.1.3 (2026-11-11): E2E out of preview, on one GPU

- **E2E is no longer a research preview and now runs on one 80 GB GPU** (it needed two). New talker (about 350M parameters) that reads the tagged reply and generates continuous voice vectors directly, a 2-step decoder, and a new speaking engine that batches every conversation in one loop. The thinker and the speaking engine share the GPU through CUDA MPS, which `scripts/start.sh` starts and `scripts/stop.sh` stops.
- Measured from a fresh install on one H100 (spoken question in, spoken answer out): first audio for one user about 0.25 s (was about 1 s); 16 users arriving within 10 s get first audio in 0.44 s median / 0.56 s P90 with no reply falling more than 0.3 s behind playback (the preview was recommended for 4–5 users on its own GPU). Full table, including 24 and 32 users and sustained multi-turn load, in [docs/deploy.md](docs/deploy.md).
- NVV-SuperBench (official prompts and metric, Gemini 3 Flash judge): English 0.75, Chinese 0.85 (preview: 0.60 / 0.77).
- Sound tags of the E2E talker: `[laughter]`, `[cough]`, `[sigh]`, `[breath]`, `<strong>…</strong>` and `<laughter>…</laughter>` (speaking while laughing). It also accepts `[cry]`, `[clear]` and `[gasp]`; these three are not benchmarked yet and the thinker does not write them on its own.
- Length guards: one reply is at most about 4.6 minutes of speech (about 960 text tokens). A longer reply ends cleanly there; an error in one conversation no longer affects the others. Tested with 4,000 characters without punctuation, in Chinese and English, next to normal requests.
- E2E weights updated on Hugging Face and ModelScope (tagged `v1.1.3`): new `talker220/`, `talker/` removed (the download is about 8 GB smaller). `base/`, `adapters/`, `e2/` and `voices/` are unchanged. The preview weights stay at tag `v1.1.0`; use them with code tag `v1.1.2`.
- `scripts/start.sh` changed: `GPU=0` instead of `THINKER_GPU` / `TALKER_GPU`; new `SLOTS`, `MPS`, `THINKER_MEM`.
- Fix: `scripts/install.sh` failed on a clean machine because the constraint files pinned `setuptools` and `pip` to versions that conflict with vLLM 0.29. The pins are removed.
- This E2E build speaks Chinese and English with one built-in voice; voice cloning stays in Tag and Flash.
- Tag, Flash and Live are unchanged; `sophon-realtime` on PyPI stays at 1.1.2.

## 1.1.2 (2026-11-11): `sophon-realtime serve` uses CUDA MPS

- `sophon-realtime serve` now runs the three stages through CUDA MPS on the GPU, as `tag/start.sh` always did. Before, they time-sliced the GPU: with 16 concurrent long replies each session got about 120 s of speech in a 170 s window (slower than real time, so listeners heard pauses); with MPS about 200 s (faster than real time), and first audio drops too. `SOPHON_MPS=0` turns it off; without the MPS tools it falls back to the old behaviour with a note.
- Re-qualified from a fresh `pip install "sophon-realtime[trt]"` and freshly downloaded weights on one H100, with the protocol from [HF discussion #1](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Tag/discussions/1): first realtime session after a cold start answered; 16 short requests at concurrency 1 / 4 / 8 / 16; long replies serially (up to 11 min of speech) and 16 concurrent with 163.84 s of silence for 4 consecutive batches plus a fresh session, then again after a fresh restart. No rejected TensorRT shapes, no stage crash, no server-side error or unexpected session end.
- `sophon-realtime` 1.1.2 on PyPI. No weight changes (weights stay at 1.1.0).

## 1.1.1 (2026-11-11): TensorRT install fix

- Fix: `pip install "sophon-realtime[trt]"` failed with pip. TensorRT 10.13 depends on the deprecated `nvidia-cuda-runtime-cu13`, whose default release cannot be built. The `[trt]` extra now pins the one installable release (`0.0.0a0`). Tested from a fresh Python 3.12 venv with plain pip: TensorRT installs, the voice runs on TensorRT, 16 users get first audio in about 1 s. `tag/install.sh` was not affected.
- `tag/install.sh` and `tag/start.sh` now print a clear warning when TensorRT is missing or off, instead of continuing silently.
- `sophon-realtime` 1.1.1 on PyPI. No weight changes (weights stay at 1.1.0).

## 1.1.0 (2026-11-11): zero-shot voice cloning (Tag, Flash), new Tag voice model

- Flash: zero-shot voice cloning ([#2](https://github.com/adventists-ai/sophon-realtime/issues/2)). Put a 3-10 s clip at `model/voices/<name>.wav` and use `"voice": "<name>"` in `/v1/chat/completions` or `/v1/realtime`; no fine-tuning or restart. Voices are re-read when the file changes, and an unknown or unreadable voice falls back to `chelsie` with a warning instead of failing the request. See [flash/README.md](flash/README.md#zero-shot-voice-cloning).
- Tag: zero-shot voice cloning ([#2](https://github.com/adventists-ai/sophon-realtime/issues/2)). Put a 3-10 s clip at `model/voices/<name>.wav` and use `"voice": "<name>"` in `/v1/chat/completions` or `/v1/realtime`; no fine-tuning or restart. New clips are prepared in the background (the voices folder is scanned every 5 s), so first audio is as fast as with a built-in voice. Unknown or unreadable voices fall back to `chelsie` with a warning. See [tag/README.md](tag/README.md#zero-shot-voice-cloning).
- Tag weights updated on Hugging Face and ModelScope (tagged `v1.1.0`): new `talker/flow.pt` and `talker/flow.decoder.estimator.fp32.onnx`. Unseen voices sound much closer to the reference; built-in voices, sound tags, intelligibility and speed are unchanged. The TensorRT engine is rebuilt automatically on the first start after the update.
- **TensorRT matters.** `pip install sophon-realtime` without `[trt]` runs the voice in plain PyTorch, about 3x slower under load (16 users: first audio ~2.4 s instead of ~0.75 s). The README now says `pip install "sophon-realtime[trt]"`, and `sophon-realtime serve` warns at start-up when TensorRT is missing.
- `sophon-realtime` 1.1.0 on PyPI with these changes (`pip install -U "sophon-realtime[trt]"`); 1.0.5, published earlier the same day, has the same code.

## 1.0.4 (2026-11-11): hard guard for long requests (Tag)

- Tag build, a hard guard that does not depend on segmenting: the flow decoder now only sees the last part of a long request (at most 2,800 mel frames with the prompt, `SOPHON_FLOW_MAX_FRAMES`; at least 50 tokens of context before the new audio, `SOPHON_FLOW_CTX_TOKENS`). If a flow call still fails, only that request loses that audio chunk; the stage and the other sessions keep running.
- Tested on one H100 with segmenting and the HTTP speech cap both switched off, so every reply ran into the old limit: 16 concurrent realtime sessions with 4,096-token replies plus 4 concurrent long HTTP requests ran with no TensorRT errors, and a fresh session afterwards answered normally. With the default settings: 32 concurrent long sessions with half of them dropping their connection abruptly mid-reply, replies without any punctuation, and Chinese and English replies over 3 minutes all ran without errors.

## 1.0.3 (2026-11-11): long replies (Tag)

- Fix: on the Tag build, a very long spoken reply (over about 60 s of audio, e.g. a session with a large `max_response_output_tokens`) could crash the TensorRT flow stage and end every open session ([HF discussion #1](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Tag/discussions/1), thanks to Trelis Research). The streaming flow decoder re-runs over the whole reply, so a long reply went past the TensorRT engine's 3000-frame profile.
- Realtime sessions now speak long replies in segments: the model writes about 120 tokens at a time, each segment ends at a sentence end, and the next one starts at once while the previous is still playing, with no gap. Each segment is short enough for the engine, so a reply has no length limit other than the session's token budget. Segment size: `SOPHON_SEG_TOKENS` (0 turns segmenting off).
- Requests that are not segmented (HTTP `/v1/chat/completions` with a large `max_tokens`) now end their speech at a sentence end before 50 s (`SOPHON_MAX_SPEECH_S`); the text reply is not cut.
- If the flow engine still fails on a batch, it now retries the requests one at a time instead of stopping the stage.
- Idle realtime sessions are kept for 300 s instead of 60 s (`idle_ttl_s`).
- Tested with Trelis Research's protocol: 16 concurrent `/v1/realtime` sessions, 80 ms float32 16 kHz frames in real time, a spoken prompt and then 163.84 s of silence, 4 batches plus a fresh session, from a fresh restart: 65 of 65 sessions completed, replies up to 288 s of audio, longest segment 41 s, no errors. First-audio latency for short replies is unchanged (about 0.35 s alone, 1.1-1.5 s at 8 and 2.1-2.4 s at 16 concurrent sessions on one H100).
- `sophon-realtime` 1.0.3 on PyPI with these changes (`pip install -U sophon-realtime`). Flash replies already reach about 160 s without this problem; the E2E build has not been tested for very long replies.

## 1.0.2 (2026-11-11): lost first realtime reply after a cold start (Tag, Flash)

- Fix: on the Tag build, the first realtime (`/v1/realtime`) session after a cold start could end with no reply, while HTTP inference worked ([HF discussion #1](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Tag/discussions/1), thanks to Trelis Research). A reply append that the framework did not accept in time was dropped for good. It is now rolled back and sent again; a speculative draft that never reached the engine is no longer treated as released; the unconfirmed-append timeout is 15 s instead of 2 s (`SOPHON_RES_TIMEOUT`).
- The server now warms itself up once it is ready: three turn questions plus one short throwaway realtime session (about 20 s), so the first real session is as fast as later ones. Set `SOPHON_WARMUP=0` to skip.
- `sophon-realtime` 1.0.2 on PyPI with these fixes (`pip install -U sophon-realtime`). The Flash plugin (`flash/plugin`) has the same fix and warm-up, tested the same way on a Flash instance.

## 1.0.1 (2026-11-09)

- `sophon-realtime` 1.0.1 on PyPI: `sophon-realtime serve` now serves the model under the name `adventists-ai/Sophon-Realtime-32B-Tag` (alias `sophon-realtime`).
- Live mode: LiveKit Agents and Pipecat examples for the OpenAI Realtime compatible endpoint (`live/examples/`), tested with livekit-agents 1.8.11 and Pipecat v1.15.0.

## 1.0.0 (2026-11-08): first public release

- First public release of the Sophon-Realtime v1 family: Sophon-Realtime-32B-Tag, Sophon-Realtime-32B-Flash and Sophon-Realtime-32B-E2E (research preview).
- One-command install and start scripts for Tag and Flash (vLLM-Omni, one 80 GB GPU), `pip install sophon-realtime`.
- Live mode: GPT-Live and OpenAI Realtime compatible gateway (`live/`).

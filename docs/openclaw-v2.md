# OpenClaw Talk with Sophon-Realtime v2 on a Mac

[OpenClaw](https://github.com/openclaw/openclaw) Talk can use Sophon's OpenAI Realtime face (`/v1/realtime`) with the v2 model as its voice, the same way as with the v1 32B ([openclaw.md](openclaw.md)). Sophon listens, takes turns and speaks; when the caller asks for something that needs OpenClaw, Sophon calls OpenClaw's `openclaw_agent_consult` tool and speaks the agent's answer.

This page covers the Mac (MLX) build: the engine in this repository's `mac_v2/`, the weights from `Sophon-Realtime-v2-29B-MLX`, served by this repository's Live gateway. Tested on a Mac Studio (M5 Max, 128 GB, mlx 0.32.5) with the 4-bit weights at tag `v2.0.3`: scripted Realtime sessions with synthetic voices, in English, German and Chinese. A development version of the same tool path ran Talk sessions with a human voice from OpenClaw's browser client (Control UI, OpenClaw 2026.12.5) and from the iPhone app (2026.12.30), in English and German. For v2 on a CUDA GPU, see [the end of this page](#v2-on-a-cuda-gpu-not-tested-with-openclaw).

## What you need

- **Model:** the weights of `Sophon-Realtime-v2-29B-MLX` (4-bit) and the engine in `mac_v2/`. The v1 32B is covered in [openclaw.md](openclaw.md).
- **A Mac:** Apple silicon, macOS 14 or later, and about 20 GB of free disk. The process peaked at 19.6 GiB in these tests ([mac_v2/README.md](../mac_v2/README.md) gives 23 GB), and it holds that for as long as the gateway runs, not only during a call. A 32 GB Mac may fit; that hasn't been tested.
- **Nothing else large in memory.** In these tests, loading v2 beside another large local model ran into swap before the first turn, twice, although free memory looked sufficient. Stop the other model first.
- **OpenClaw:** a running OpenClaw gateway that can reach the Mac over the network (a LAN or a VPN such as Tailscale), and Talk working from OpenClaw's browser client (Control UI).
- **Sophon code:** current `main`.

## 1. Install

The v2 engine is in this repository's `mac_v2/` and the gateway in `live/`; the weights come from the Hugging Face package.

```bash
git clone https://github.com/adventists-ai/sophon-realtime.git
cd sophon-realtime
bash mac_v2/install.sh     # ~/sophon-mac-v2, its own Python environment and the weights (about 19 GB)
```

- `install.sh` makes `~/sophon-mac-v2/.venv` with the engine's packages (the versions the model card pins) and the gateway's, and downloads the weights to `~/sophon-mac-v2/models` (`SOPHON_HOME` and `SOPHON_MODELS` move them). A v1 install (`mac/install.sh`, `~/sophon-mac`) is left alone: v2 pins newer MLX packages. See [mac_v2/README.md](../mac_v2/README.md).
- Check the engine on its own first: `~/sophon-mac-v2/.venv/bin/python mac_v2/infer.py ~/sophon-mac-v2/models question.wav --voice chelsie --out reply.wav` (a 16 kHz mono question).

## 2. Start the Realtime gateway with a key

Make a key as for v1 (`~/.config/sophon/realtime.keys`, [openclaw.md step 2](openclaw.md#2-start-the-realtime-gateway-with-a-key)). Then start the gateway from the checkout:

```bash
cd sophon-realtime
SOPHON_LIVE_REALTIME_KEYS_FILE=$HOME/.config/sophon/realtime.keys \
SOPHON_MAC_V2_TOOLS=1 \
SOPHON_LIVE_TOOL_TIMEOUT=180 \
SOPHON_TOOL_FILL=1 \
LIVE_HOST=<this Mac's LAN or VPN address> \
bash mac_v2/start_live.sh
```

- `mac_v2/start_live.sh` runs the gateway (`--engine mlx`, port 8780 unless `LIVE_PORT` says otherwise) with `SOPHON_MAC_VERSION=2` in the environment `install.sh` made. The gateway loads the engine from this checkout's `mac_v2/` and serves it through `MlxV2Adapter`; without `SOPHON_MAC_VERSION=2`, it runs v1 as before. `LANG_=zh` loads the model for Chinese; the system prompt stays the English one unless the model folder has a `system_zh.txt`.
- **`SOPHON_MAC_V2_TOOLS=1` is needed for Talk.** Function calling on the v2 Mac engine is off by default. Without the switch the gateway starts and talks, but it logs that the declared tools are ignored and never calls OpenClaw's consult, so Talk can chat and nothing more.
- The gateway refuses to start if the engine it is given lacks the changes it needs, and says what is missing (see Troubleshooting).
- `mac/start_live.sh` is for v1 and uses the v1 install's environment.
- The gateway loads a transcript model for what you say (`mlx-community/Qwen3-ASR-0.6B-8bit`, about 1 GB more), so OpenClaw can show your side of the conversation. In scripted English and German turns it gave a transcript for 23 of 23 turns, a median 0.7 s after the end of speech, with the same calls as without it; it has not run in a Talk session with this code. `SOPHON_LIVE_ASR=""` turns it off: OpenClaw then shows no transcript of what you said, and the gateway's argument-grounding guard is off (it needs the transcript). The timing runs below had it off.
- `--host`, the plain `ws://` connection, the key on `/v1/live/sessions`, `SOPHON_LIVE_TOOL_TIMEOUT` and `/health`: as for v1 ([openclaw.md step 2](openclaw.md#2-start-the-realtime-gateway-with-a-key)).
- Loading takes about a minute the first time after a reboot (19 GB read from disk), a few seconds later. Wait for `/health` before starting Talk.

### Settings

All are read once, when the gateway starts.

| Setting | Default | What it does |
|---|---|---|
| `SOPHON_MAC_V2_TOOLS=1` | off | Turns function calling on for sessions that declare tools. Off: declared tools are ignored with a warning and every turn takes the plain reply path. Talk needs it on. The settings below only apply with it. |
| `SOPHON_TOOL_FILL=1` | off | Says one short line ("Let me check." / "Moment, ich schaue nach." / "我查一下。") in the turn's language when a call is decided, then ends that response, as the GPU gateway does. Off: nothing is spoken before a call. Recommended for Talk: an agent consult is otherwise silent from your question to the answer. |
| `SOPHON_EARLY_FILL=2` | off | With `SOPHON_TOOL_FILL=1`: starts that line while the call's arguments are still being written, as soon as the question's first two words show its language (a number of words, or `first` for at once in the conversation's language; anything else is off). Off: the line comes once the call is complete. In a Talk session it came about 1.5 s sooner (1.1 s instead of 2.6 s after the end of speech in English), with the call at the same time (#64). |
| `SOPHON_PROMISE_CALL=1` | off | Takes a call the model writes after a spoken lead-in ("Let me check that for you." and then the call); the lead-in stands in for the fill line. Off: words before a call end the turn without the call (see Limits). On a set of number-heavy questions, 15 of 21 lookups were called instead of 9 of 21, and no ordinary turn called (#71). Any other value is off. |
| `SOPHON_TOOL_DECIDER=thinker` | first token | Lets the finished thought decide call or speech, as the GPU gateway does. The default decides from the first output token, with thinking off. Same calls in the test below, but slower. |
| `SOPHON_TTS_FRAME_CAP=1` | off | Bounds each utterance's length by its number of characters, so a reply that runs on after its last word is cut. Off in the runs below; the weights from `v2.0.2` on end replies on their own. |

**Language.** There is nothing to set. `LANG_` (en or zh) picks the system prompt (`system_<lang>.txt` in the model folder, else `mac_v2/system_en.txt`) and the default speech language. Each utterance is then spoken with the codec language tag of its own words (English, German or Chinese), and with tools, the line before a call and the replies follow the language of your request. Numbers are spoken as words in the utterance's language. English was loaded in every run; German and Chinese questions were answered in German and Chinese.

## 3. Point OpenClaw Talk at Sophon

Same as for v1: follow [openclaw.md step 3](openclaw.md#3-point-openclaw-talk-at-sophon), including its notes on the iOS app, Apple Watch, the key as a keychain item or SecretRef, `consultRouting`, and how to go back. Only the address changes if you use another host or port.

```json5
// sophon-talk.json5
{
  talk: {
    realtime: {
      provider: "openai",
      mode: "realtime",
      transport: "gateway-relay",
      brain: "agent-consult",
      model: "gpt-realtime-2.1",         // any non-GPT-Live name; Sophon ignores it
      providers: {
        openai: {
          baseUrl: "ws://<sophon-host>:8780/v1/realtime",
          apiKey: "keychain:sophon-realtime:openclaw",
          model: "gpt-realtime-2.1",
          speakerVoice: "alloy",         // Sophon speaks with the voice it was loaded with
        },
      },
    },
  },
}
```

```bash
openclaw config patch --file sophon-talk.json5 --dry-run    # check
openclaw config patch --file sophon-talk.json5
```

With tools declared (Talk always declares the consult tool), OpenClaw's Talk instructions are used in Sophon's prompt.

## 4. First test

1. Use headphones, or the iPhone app with the phone at your ear. The relay path has no echo cancellation of its own, and on the iPhone's loudspeaker the app cut off every reply in our test (see Limits). On iOS 27.3, use headphones until your OpenClaw app has the fix for the crash under Limits.
2. Close other OpenClaw clients that might open Talk (Sophon holds one conversation at a time).
3. In the Control UI, start Talk and say "Hi, how are you?". Sophon answers directly, with no tool call.
4. Ask "What's on my calendar tomorrow?". About 2.5 s after you stop, Sophon calls the consult (with `SOPHON_TOOL_FILL=1` it says "Let me check." at that moment). It is silent while OpenClaw's agent works, then speaks the answer.
5. Ask something in another language, for example "Wie spät ist es in Tokio?". The answer comes in that language, and so does the line before a call.
6. Interrupt a long answer: playback stops and Sophon listens.
7. End Talk.

## What was measured

Mac Studio, M5 Max, 128 GB, 4-bit, function calling on (`SOPHON_MAC_V2_TOOLS=1`) in the columns with tools, the same scripted OpenAI Realtime client and the same 24 English and German cases for every row (12 that need a lookup or an action, 8 that must not call, 4 ambiguous), spoken by macOS synthetic voices, one run per case. Times are from the end of speech. Medians, p90 in brackets. The two columns with tools are on the weights at tag `v2.0.3`; the first two columns were measured earlier, on the launch weights.

| | v1 32B (reference) | v2, conversation only | v2 with tools, defaults | v2, `SOPHON_TOOL_DECIDER=thinker` |
|---|---|---|---|---|
| Lookups called / ordinary turns called | not scored | no calls | 12/12 / 0/8 | 11/12 / 0/8 |
| End of speech → tool call | 1.55 s (2.08) | – | 1.61 s (2.03) | 2.89 s (3.45) |
| Tool result → first audio | 0.45 s (0.46) | – | 0.41 s (0.52) | 0.66 s (1.12) |
| Ordinary turn → first audio | 0.48 s (2.36) | 0.64 s (1.02) | 0.57 s (0.65) | 2.42 s (4.24) |
| Audio before a call | none | – | none | none |

- **The thinker decider made the same calls** on these cases except one (it asked to confirm before cancelling a meeting), and is about 1.3 s slower per call and 1.9 s slower on every ordinary turn: on the Mac the thinker and the speaker share one GPU, and each decision waits for about 40 think tokens. The default is the first-token decision; the thinker mode is there for parity with the GPU gateway.
- **With the fill line** (`SOPHON_TOOL_FILL=1`): the same calls, call 1.56 s (2.03). With audio played in order from when it arrives, the first voiced sound of the answer is heard 0.69 s (0.95) after a tool result, against 0.62 s (0.87) without the line; on ordinary turns 0.73 s (1.03) either way. The line plays once the call has been written, so it doesn't make the first sound earlier than the call.
- **With OpenClaw's own Talk session** (its instructions of about 10,000 characters and its consult tool with several arguments, replayed by the scripted client; 4 lookup questions, 3 runs each): 12 of 12 called. The call comes 2.6 s after the end of speech (2.5 to 2.8 s; the first call after a start 4.9 s), against 1.6 to 1.7 s with a short prompt and a one-argument tool: the model writes all the arguments before the call can go. With `SOPHON_TOOL_FILL=1` the line starts at that moment (2.55 s), not earlier.
- **Transcript model on** (the default; 19 scripted items, 23 turns, one run): a transcript for every turn, the same calls as without it, first audio on ordinary turns 0.65 s against 0.59 s, memory 20.6 GiB against 19.6 GiB.
- **Protocol:** the OpenAI Realtime protocol suite (18 tests) passes, apart from the two tests that are incompatible with the Mac engine on v1 too. Abnormal disconnects (no close frame) mid-audio and mid-consult release the engine for the next session, 3 of 3.
- **Chinese:** the 12 lookup and chat prompts in Mandarin: 6 of 6 lookups called, none of 4 ordinary turns, call 1.61 s, first audio 0.66 s.
- **Language and numbers:** German replies get the German codec tag: Whisper heard 11 of 12 German conversation replies as German (10 of 12 without the tag). With tools, the replies to 12 German and English turns full of times, prices and dates, replayed through the number words, reach the talker with no digit or symbol left (65 sentences).
- **With a human voice through OpenClaw:** two Talk sessions from the browser client, English and German, consults answered by OpenClaw's agent (with web search) and spoken. What they found: a crash on a question asked while a reply was still queued and English number words in German sentences, both fixed in the code this page describes, and audible breaths and long silences after short replies, which came from the talker weights and are fixed from `v2.0.2` on (#36).
- Small samples, synthetic voices, one machine; the numbers are descriptive, not targets.

## Limits

- **A spoken promise without a call.** Sometimes the model says "I need to check that…" and then no call follows: once speech has started, a call is no longer taken, so nothing is spoken before a call. With `SOPHON_PROMISE_CALL=1`, a call written after such a lead-in is taken (see Settings); a promise with no call written after it stays a promise. In German it sometimes says that the question is general knowledge instead of calling. Ask again, or more directly.
- **Names.** Sophon hears names from the audio, and can mishear them ("Harbor Books" became "Harrods"); OpenClaw's agent gets the misheard name.
- **One call per user turn**, and the history keeps the last 3 turns as spoken: a follow-up about an earlier tool result only sees what was said about it.
- **Silence during a consult.** With the fill line, one line at the call, then silence until the agent answers (5 to 25 s in the Talk sessions).
- **Voice.** One voice per engine, set at start with `--mlx-voice` or `SOPHON_MLX_VOICE`: a built-in voice (default `chelsie`, an English voice, so German has an English accent) or a 3 to 12 s recording of one speaker, which is cloned (the recording is checked before the model loads). With a cloned voice and `SOPHON_TOOL_FILL=1`, the cached fill line can sit at a different pitch from the answers ([#73](https://github.com/adventists-ai/sophon-realtime/issues/73)).
- One conversation at a time; a new session waits up to 20 s for the previous one to give the model back. Restarting the gateway ends the call. The memory stays in use while the gateway runs.
- **iPhone loudspeaker.** With the iPhone app on its loudspeaker, each reply was cancelled about a second in, before the consult went out (3 of 3 turns). With the phone at the ear the same setup worked. The cancel comes from the app: on this relay path it stops a reply when its microphone picks up sound while the reply plays. Use the earpiece or headphones.
- **iOS 27.3.** After the update to iOS 27.3, the OpenClaw iPhone app (2026.12.30) closed about 5 s after each reply started, on the earpiece as well (4 of 4 calls). This is an OpenClaw app bug on the relay path ([openclaw/openclaw#210866](https://github.com/openclaw/openclaw/issues/210866)), fixed in [openclaw/openclaw#210971](https://github.com/openclaw/openclaw/pull/210971) but not yet in an App Store build when this was written. That report says headphones connected before Talk starts avoid it.
- Not tested: room speakers instead of headphones, the macOS app, Apple Watch, Android, a 32 GB Mac, Chinese (or German, `LANG_=de`) as the load language, and the transcript model in a Talk session.

## Troubleshooting

| What you see | Likely cause | What to do |
|---|---|---|
| Start fails: "lacks settle() and the worker's stop job" | `SOPHON_MAC_V2_DIR` points at an older engine, such as the Hugging Face package's own `engine.py` | unset `SOPHON_MAC_V2_DIR` to use `mac_v2/` |
| Start fails: "no v2 engine.py in …" | the checkout has no `mac_v2/`, or `SOPHON_MAC_V2_DIR` names a folder without `engine.py` | update to current `main`; unset `SOPHON_MAC_V2_DIR` |
| Start fails: "'engine' was already imported from …" | another engine folder (for example v1's `mac/`) is on `PYTHONPATH` | start with `bash mac_v2/start_live.sh` in a clean shell, without `PYTHONPATH` |
| `ModuleNotFoundError: websockets` (or `aiohttp`) | the gateway's packages aren't in the v2 environment | run `bash mac_v2/install.sh` again |
| Sophon talks but never consults; log: "declared tools are ignored" | function calling is off, or isn't in your checkout | start with `SOPHON_MAC_V2_TOOLS=1`; update to current `main` |
| On the iPhone's loudspeaker, replies stop after about a second | the app cancels a reply when its microphone hears sound during playback | use the earpiece or headphones; see Limits |
| The iPhone app closes about 5 s after a reply starts (iOS 27.3) | an OpenClaw app bug on the relay path | connect headphones before starting Talk, or update the app once it has the fix; see Limits |
| Mac swaps, first reply takes many seconds | another large model or app is using the memory | stop it; v2 needs about 20 GB on its own |
| German sounds like another language, or numbers are read in English | an engine without the language tag, or a checkout without the number words | update to current `main` |
| A breath before sentences, or seconds of silence after a short reply | talker weights from before `v2.0.2` | update the weights to `v2.0.3` or later (CHANGELOG.md) |
| Noise or babble after the last word | the talker didn't end on time | `SOPHON_TTS_FRAME_CAP=1` |
| Sophon says it will check, and nothing happens | speech came before the call, so the call was dropped | ask again; see Limits |
| OpenClaw's agent gets misspelled names | Sophon misheard them | see Limits (Names) |
| 401, 403, no connection, session refused, consult timeout | as for v1 | see [openclaw.md, Troubleshooting](openclaw.md#troubleshooting) |

## v2 on a CUDA GPU (not tested with OpenClaw)

The v2 runtime for CUDA is in [`v2/`](../v2/README.md). This repository's Live gateway runs in front of it with `--engine-type v2` ([live/README.md](../live/README.md)) and serves the same OpenAI Realtime endpoint (`/v1/realtime`) that this page uses, so OpenClaw would point `baseUrl` there and the rest of step 3 would be the same. This hasn't been run with OpenClaw. Two things to check first: the gateway's listen address and key file (step 2), and that the engine's own lead-in before a call suits Talk (on the Mac that is `SOPHON_TOOL_FILL=1`).

---
license: apache-2.0
language: [en, zh, ja, ko, de, fr, es, ru, it, pt, vi, th, ar, yue]
library_name: mlx
tags:
- mlx
- audio
- speech
- full-duplex
pipeline_tag: audio-to-audio
base_model:
- adventists-ai/Sophon-Realtime-v2-29B
base_model_relation: quantized
---

# Sophon-Realtime v2 (29B), MLX, 4-bit (Apple silicon)

Sophon-Realtime v2 running locally on a Mac: a full-duplex voice assistant that hears, decides when to speak, thinks while it
speaks, and can be interrupted. Audio goes straight into the model; there is no speech-to-text step. One 27B weight is the turn
judge, the thinker and the speaker.

vLLM and vLLM-Omni need a CUDA GPU, so this package brings its own engine for MLX.

**In this repository** `mac_v2/` holds the engine's code and the Hugging Face package
[`Sophon-Realtime-v2-29B-MLX`](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX) the weights. `bash mac_v2/install.sh`
sets up both (see Install). The rest of this page is the package's model card, with the commands written for this folder. The v1 Mac
release in `mac/` is separate and unchanged.

Other builds: [full precision](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) · [4-bit for one 32 GB GPU](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-4bit) · [GGUF for llama.cpp](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF) · [live demo](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2)

| File | What it is | Size |
|---|---|---|
| `thinker_mlx/` | DuplexJev-27B language model, 4-bit (mlx-lm, group size 64, 4.5 bits per weight) | 14 GB |
| `ear/` | DuplexJev-27B audio tower and projector, bf16 | 0.75 GB |
| `talker/` | Sophon-TTS-Flash r15 with the v2 voices (the same talker weights as the GPU release), mlx-audio `qwen3_tts`, bf16 | 4.2 GB |
| `engine.py` | the full-duplex engine | |
| `live.py`, `aec.py` | talk to it with a microphone and speakers; echo cancellation | |
| `sim.py` | drive the engine with recorded speech at real-time speed (tests and benchmarks) | |
| `infer.py` | offline: one spoken question in, one spoken answer out | |
| `system_en.txt`, `system_en_tags.txt`, `system_zh_tags.txt` | system prompts: the default one, and two that let the model write sound tags | |

How the system thinks while it speaks (architecture, the five rules of *speak early, commit late*, pacing, a controlled comparison): see the [29B card](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B#how-it-works-speak-early-commit-late).

## Requirements

- Apple silicon Mac, macOS 14 or later. Tested on: Mac Studio, M2 Ultra, 192 GB, macOS 27.2; AWS EC2 `mac2-m1ultra` (M1 Ultra, 128 GB), macOS 26.7.
- About 23 GB of memory while running. It should fit a 32 GB Mac; **that has not been tested**.
- 20 GB of disk.
- A microphone. A Mac Studio or Mac mini has none built in.

## Install

From a checkout of this repository:

```bash
bash mac_v2/install.sh      # ~/sophon-mac-v2: a Python environment (.venv) and the weights (models/, ~19 GB)
```

It checks the Mac (Apple silicon, macOS 14, 32 GB), installs the packages below with uv, downloads the weights (from ModelScope
with a PyPI mirror when Hugging Face can't be reached, or with `SOPHON_SRC=ms`), and writes the command `~/sophon-mac-v2/sophon-v2`.
`SOPHON_HOME` and `SOPHON_MODELS` move the install and the model folder. The code runs from the checkout; the v1 install
(`mac/install.sh`, `~/sophon-mac`) is not touched, as v2 pins newer MLX packages.

By hand:

```bash
hf download adventists-ai/Sophon-Realtime-v2-29B-MLX --local-dir ~/sophon-mac-v2/models
uv venv --python 3.12 ~/sophon-mac-v2/.venv && source ~/sophon-mac-v2/.venv/bin/activate
uv pip install mlx==0.32.5 mlx-lm==0.32.2 mlx-audio==0.6.9 mlx-whisper transformers soundfile numpy scipy sounddevice livekit
```

In mainland China, download from ModelScope and use a PyPI mirror:

```bash
modelscope download --model AdventistsAI/Sophon-Realtime-v2-29B-MLX --local_dir ~/sophon-mac-v2/models
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
```

`mlx-whisper` is only used by `sim.py bba` to transcribe the replies for scoring. The model itself never transcribes.

## Use

Talk to it (`sophon-v2` runs `mac_v2/live.py --root ~/sophon-mac-v2/models`; by hand, run that from the environment above):

```bash
~/sophon-mac-v2/sophon-v2              # English; echo cancellation on, so speakers are fine
~/sophon-mac-v2/sophon-v2 --lang zh    # Chinese
~/sophon-mac-v2/sophon-v2 --no-aec     # with a headset
~/sophon-mac-v2/sophon-v2 --list       # list audio devices; pick with --in / --out
```

The other scripts take the model folder as their first argument. Run them from the repository root with
`~/sophon-mac-v2/.venv/bin/python` (or the environment activated); `M=~/sophon-mac-v2/models` below.

**Typing.** While `live.py` runs you can also type a message and press Enter. It is answered by voice like a spoken turn (whatever is playing stops) and stays in the conversation, so speech and text can be mixed. In `sim.py` scripts the step is `type:TEXT`, e.g. `"type:What is the capital of Canada?,wait_reply,say:q1.wav,wait_reply"`.

**Voice cloning.** `sophon-v2 --voice my_voice.wav` (a 3–12 s recording of one speaker) speaks with that voice; `speaker_encoder.safetensors` (the talker's own speaker encoder, 24 MB) turns the recording into the voice. In `sim.py`: `SIM_VOICE=my_voice.wav`. In live mode: `SOPHON_MLX_VOICE=/path/my_voice.wav bash mac_v2/start_live.sh` (the gateway's `--mlx-voice`); the recording is checked before the model loads, the voice then holds for every conversation of that process, and a client's `voice` setting cannot name a file. Only clone your own voice or a voice you have permission to use.

Without a microphone, play recorded speech into the engine at real-time speed and get the conversation back as a wav
(left channel = user, right channel = model):

```bash
REC=out.wav python mac_v2/sim.py $M script "say:q1.wav,wait_reply,say:q2.wav,wait_reply"      # two turns
REC=out.wav python mac_v2/sim.py $M script "say:q1.wav,wait_audio:2.5,say:q2.wav,wait_reply"  # the user cuts in 2.5 s into the reply
```

One question, offline: `python mac_v2/infer.py $M question.wav --voice chelsie --out reply.wav`

Input wavs for `sim.py` are 16 kHz mono.

**Tests.** `python3 -m unittest discover -s mac_v2/tests -q` from the repository root. The language-tag, tool-schema and
tool-config tests need only the standard library; the others need MLX and are skipped without it.

### As an OpenAI Realtime server (the Live gateway)

The Live gateway in `live/` serves this engine at `/v1/realtime`, as `mac/start_live.sh` does for v1:

```bash
bash mac_v2/start_live.sh               # English, on 127.0.0.1:8780
LANG_=zh bash mac_v2/start_live.sh      # Chinese
```

It runs `python -m sophon_live.gateway --engine mlx` with `SOPHON_MAC_VERSION=2` in the environment `install.sh` made, and holds one
conversation at a time.

**Function calling** is off by default: `SOPHON_MAC_V2_TOOLS=1 bash mac_v2/start_live.sh` turns it on (without it, declared tools
are ignored with a warning, as before). Then, when a session declares tools, every turn goes through the tool path (`v2_tools.py`): the first decoded token
decides whether the reply is a call or speech, so nothing is said before a call. Any function with string, number, integer or boolean
parameters (optional `enum`) can be declared; a call is sent only when the reply is exactly one complete call to a declared function
with valid arguments. The call ends its response at once and the answer to the result comes as a new response. While a call is still
unanswered, a further remark is answered as talk unless the model is very sure it wants another call. A call left without a result
for `SOPHON_LIVE_TOOL_TIMEOUT` seconds (default 120) gets a short spoken reply that no answer came. The session instructions become the
tool path's system prompt, and its text is sent while it is spoken. In English and German the talker gets numbers as words
(`de_numbers.py`, `en_numbers.py`): times, dates, prices, years, ranges, temperatures, and phone numbers digit by digit, so a digit
string streamed word by word is not misread. `SOPHON_TOOL_FILL=1` says a short line ("Let me check.",
"Moment, ich schaue nach.", "我查一下。") when a call is decided, in the language of the user's words in the call, as the GPU
gateway's fixed lead-in does; off by default, so nothing is said before the answer. The line comes once the call is
complete, so with a long prompt or many arguments it can come seconds after the user stopped talking; `SOPHON_EARLY_FILL=2`
starts it while the arguments are still being written, as soon as the question's first two words show its language (a number of
words, `first` for at once in the conversation's language; anything else, `off` by default, `0`, `false` or `no` included, is off). A call that then does not parse is followed by
the fixed fallback reply. `SOPHON_TOOL_DECIDER=thinker` lets the
finished thought decide, as the GPU gateway does: the turn is decoded with thinking on, and after the thought the first token
decides between a call and speech. On a Mac the thinker and the speaker share one GPU, so every turn, calls and ordinary replies
alike, waits for the thought. The first token decides a turn, so a reply that starts with words ("Let me check that for you.")
and only then writes the call ends with those words and no call. With `SOPHON_PROMISE_CALL=1` such a call is taken when the words
before it are a lead-in (a promise of a lookup, "Sure.", or a last clause that promises it after saying what the assistant cannot
do; fixed phrases in English, German and Chinese, `lookup_promise.py`): the lead-in is spoken to its end and stands in for the
`SOPHON_TOOL_FILL` line. Words that answer something (a digit, a clause with content, a hedge) are not a lead-in, and the call
after them is dropped as before. Nothing is forced: a reply without a call stays a reply. Nothing changes while a call is
unanswered. Any other value is off (the default). Settings are read once at start
(`tool_config.py`: `SOPHON_CALL_P`, `SOPHON_CALL_FORCE`, `SOPHON_TOOL_DECIDER`, `SOPHON_TOOL_FILL`, `SOPHON_EARLY_FILL`, `SOPHON_PROMISE_CALL`,
`SOPHON_FMT_SCHEMA`, `SOPHON_TTS_FRAME_CAP`, `SOPHON_TOOL_GUIDE_FILE`).

Without tools, or with function calling off, it is conversation only: session instructions are not applied (the model keeps its system prompt), and each reply's
text arrives once it has been generated. `SOPHON_LIVE_ASR` names the input
transcript model (default `mlx-community/Qwen3-ASR-0.6B-8bit`; empty for none). Keys (`SOPHON_LIVE_REALTIME_KEYS_FILE`), host and
port work as for v1: see `live/README.md` and `mac/README.md`.

### Computer use with one model (optional)

The engine can also be the eyes and hands of a computer-use agent such as SGLive: the Live gateway serves the same model, with the
DuplexJev-27B vision tower added, as an OpenAI Chat Completions endpoint that takes screenshots. The language weights are the ones
the engine already holds, so this adds the vision tower's 0.9 GB, not a second copy of the 27B. Needs `pip install mlx-vlm==0.8.5`.

```bash
hf download adventists-ai/Sophon-Realtime-v2-29B --include "vision/*" --local-dir ~/sophon-v2-vision
python mac_v2/make_executor_dir.py ~/sophon-mac-v2/models ~/sophon-v2-vision/vision ~/sophon-mac-v2/executor
SOPHON_MLX_EXECUTOR=~/sophon-mac-v2/executor SOPHON_MAC_V2_TOOLS=1 bash mac_v2/start_live.sh   # executor on 127.0.0.1:8782
```

Point the agent's executor at `http://127.0.0.1:8782/v1` with `chat_template_kwargs: {"enable_thinking": false}`. Measured on an
M4 Pro (48 GB) with SGLive's browser test pages: email, calendar, a flight changed mid-task and a food order all done correctly,
about 12 s a step (a screenshot is cut to about 960x600, about 1400 prompt tokens); the executor and the voice share the GPU, so a
step slows the spoken reply. Off unless `--mlx-executor` / `SOPHON_MLX_EXECUTOR` is given.

### Sound tags (optional)

The talker can laugh, sigh and stress a word when the text carries a tag: `[laughter]`, `[sigh]`, `[breath]`, `<strong>word</strong>`.
With the tag prompt the model writes such tags itself where they fit (a joke, good news, a tired user, a correction):

```bash
SOPHON_TAGS=1 SIM_SYS=mac_v2/system_en_tags.txt REC=out.wav python mac_v2/sim.py $M script "say:q1.wav,wait_reply"
SOPHON_TAGS=1 SIM_SYS=mac_v2/system_zh_tags.txt SIM_LANG=zh REC=out.wav python mac_v2/sim.py $M script "say:q1.wav,wait_reply"
```

Off by default. In our test of 8 emotional turns per language the model tagged 2 (English) and 3 (Chinese) replies; latency and
Big Bench Audio accuracy are unchanged by the prompt (measured on the GPU release: 96 % with and without it).

## What the engine does

- **Turn-taking by the model itself.** 20 ms energy VAD finds pauses; at each pause the model is asked whether the user has
  finished. A pause in the middle of a sentence is not taken as the end of the turn. After 2 s of silence it replies anyway.
- **Think while speaking.** The speaker starts at once and writes clause by clause; each clause sees the part of the thought that
  has really arrived; the conclusion waits for the thought to finish.
- **One voice per sentence.** Text goes into the talker while the speaker is still writing (Qwen3-TTS streaming text), so a sentence is spoken in one breath. The talker is never run on padding while more text is coming (it would start inventing words), so each sentence is synthesised once it is complete; only the first sentence is spoken while it is being written, for a fast first sound. `SOPHON_CHARSTREAM=0` returns to clause-by-clause synthesis.
- **No early conclusions.** While the thought is still running, a clause that states a verdict (yes / no / valid / invalid) or a
  number is held back; the speaker says a short "Let me ..." instead and gives the answer when the thought has arrived
  (`SOPHON_VG`, `SOPHON_VGN`, both on by default). About one everyday answer in six starts with such a filler.
- **Barge-in.** When the user speaks over a reply, playback stops; the history keeps only what was actually heard.
- **Merge.** If the user goes on talking right after the model took the turn, that reply is dropped and both parts become one turn.
- **Multi-turn.** The last 4 turns stay in context (user audio and the assistant's text).
- **Echo cancellation** (WebRTC AEC3), so the model does not hear its own voice from the speakers as the user.

On one GPU the turn judge, thinker, speaker and talker take turns. The system prompt, the history and the user's audio are computed
once and kept as KV snapshots; the turn question and every clause of the reply branch from a snapshot.

## Measured

**This build (2026-12-08)**: the talker now speaks each sentence as one continuous synthesis (text is streamed into it while the speaker writes; commas no longer restart the voice), the talker weights are r15 with the v2 voices, and the guard also holds a validity verdict in the middle of a sentence. First measurements on an M1 Ultra (128 GB): first sound 1.1 s after a short question, peak memory 22.9 GB. Big Bench Audio for this build is being measured; the numbers below are from the previous build (clause-by-clause synthesis) on an M2 Ultra.


Mac Studio, M2 Ultra, 192 GB. Self-measured. Speech fed at real-time speed through `sim.py`; times are from the end of the user's
speech to the first sound of the reply. The questions were spoken by the macOS built-in voices.

| Test | Result |
|---|---|
| 30 short everyday questions, English | median **1.12 s**, P90 1.57 s |
| 20 short everyday questions, Chinese | median **0.96 s**, P90 1.51 s |
| One conversation of 30 turns (English) / 20 turns (Chinese) | 0.79 to 1.9 s (median 1.05 s) / 0.80 to 1.67 s; memory stays at 23.0 GB |
| User cuts in | playback stops 0.08 to 0.11 s after the user starts |
| Pause of 0.9 s inside a sentence | P(finished) 0.02 to 0.04: the model waits |
| Echo at -6 dB, 35 ms delay (simulated), echo cancellation on | no self-interruption in 6 s of playback; the user can still cut in |
| Big Bench Audio, 130 random questions (10 to 50 s long), spoken reply judged | **94.6 %** correct; first sound median 1.62 s, P90 2.67 s |
| 2 / 3 / 4 conversations at once (one process each) | first sound median 1.15 / 1.46 / 1.90 s |
| Memory, peak | 23.0 GB per process |
| Generation speed | 36.6 tokens/s; prompt 170 to 275 tokens/s |
| Talker | first chunk 0.16 s, about 2.6 times faster than real time |

Big Bench Audio: the question audio is streamed in, the model decides when to answer, the spoken reply is transcribed with
whisper-large-v3-turbo and judged by GPT-4.1 with a strict prompt (no clear final answer, or conflicting answers, counts as wrong).
130 questions is a small sample: the 95 % interval is about plus or minus 4 points.

The short-question times are with the number guard on (see below). With `SOPHON_VGN=0` the same questions start at a median of
0.99 s (English) and 0.87 s (Chinese), and Big Bench Audio drops by about 3 points.

## Known limits

- **Not tested with a real microphone.** The test machine had none. `live.py` was run up to its "no microphone" message; echo
  cancellation was tested with simulated echo only. Reports from real use are welcome.
- **Reasoning answers come later than on a GPU server.** One GPU shares its time between thinking and speaking: on Big Bench
  Audio the reply is finished about 20 s after the question (the Linux release says the answer after about 11 s).
- **Long questions start later.** The whole utterance is read into the model at the pause: about 13 tokens per second of speech.
  A 30 s monologue adds about 1 s.
- **Multi-sentence monologues.** At a pause after a complete sentence the model may start to answer; when the user goes on, it
  stops and merges. On Big Bench Audio this happened audibly in about one question in six.
- **System prompt is English.** In Chinese it answers in Chinese; set your own prompt in `system_zh.txt` in the model folder.
- Tool calling only through the Live gateway (`start_live.sh`), not in `live.py`.
- A model that says something first ("Let me check that.") and only then writes a call: once speech has started, that call is
  not sent (nothing is said before a call, and nothing after the first word turns into one).

## Troubleshooting

**`No usable microphone`.** Plug one in (USB microphone or headset), or pick a device: `sophon-v2 --list`, then `--in N --out M`.

**It interrupts itself on speakers.** Keep echo cancellation on (the default). Bluetooth, AirPlay and HDMI outputs add more than
500 ms of delay, which the echo canceller cannot follow: use a wired headset with `--no-aec`, or the built-in speakers.

**The first reply is slow.** The first run after a reboot reads 19 GB from disk (about a minute); `live.py` then warms the model
up before it says "Ready". Later starts take a few seconds.

**`Received parameters not in model: speaker_encoder...` when loading a talker.** That is the original Sophon-TTS-Flash
checkpoint. The `talker/` in this repository already has those tensors removed; use it as is.

**`ValueError: Slice indices must be integers or None` in `cache.py`.** A KV cache was copied without its offset. Copy caches
with `Brain.cp()`. The 27B model has linear-attention layers whose state cannot be trimmed, so the engine copies snapshots
instead of trimming (`trim_prompt_cache` does not work on this model).

**Out of memory, or the Mac starts swapping.** Close other apps. The three parts need about 21 GB plus the KV snapshots.

**Download from Hugging Face is slow in mainland China.** Use ModelScope (see Install).

**Can I use vLLM or vLLM-Omni on a Mac?** No. They need CUDA. On a Linux GPU server use the main release
(`Sophon-Realtime-v2-29B`), which runs the same model on vLLM.

**Can I convert the weights myself?** Yes: `mlx_lm.convert` handles the language model (architecture `qwen3_5`) once the
`language_model.*` tensors are split out of the DuplexJev-27B checkpoint and the config's `model_type` is set to `qwen3_5`.
A conversion on the CPU backend differs from one on a Mac in about 0.2 % of the 4-bit values (rounding); the files here were
converted on the Mac they were tested on.

## How the files were made

`thinker_mlx/` was produced on the Mac with `mlx_lm.convert` (4-bit, group size 64) from the bf16 weights of
`adventists-ai/DuplexJev-27B`. `ear/` holds the audio tower and projector tensors of the same checkpoint, unchanged. `talker/` is
Sophon-TTS-Flash without the speaker-encoder tensors (a custom-voice model does not use them); the other tensors are unchanged.
`Session` in `engine.py`, `live.py`, `aec.py` and `mlx_ear.py` come from the first Sophon-Realtime Mac release.

License: Apache-2.0.

## Citation

How v2 thinks while it talks is described in the technical report [*Speak Early, Commit Late*](https://arxiv.org/abs/2612.12517) (arXiv:2612.12517).

```bibtex
@misc{jin2026speakearly,
  title         = {Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model},
  author        = {Jin, Jie and Ma, Ziyin and Yin, Min and Chen, Jinyu and Song, Haigang and Zhang, Zhaoyi and Yang, Shude and Yao, Yu},
  year          = {2026},
  eprint        = {2612.12517},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.12517}
}
```

Which speech representation the voice side should generate is studied in [*Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets*](https://arxiv.org/abs/2612.14317) (arXiv:2612.14317).

```bibtex
@misc{jin2026writability,
  title         = {Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets},
  author        = {Jin, Jie and Ma, Ziyin and Yin, Min and Chen, Jinyu and Song, Haigang and Zhang, Zhaoyi and Yang, Shude and Yao, Yu},
  year          = {2026},
  eprint        = {2612.14317},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.14317}
}
```

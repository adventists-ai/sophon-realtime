<p align="center">
  <img src="docs/assets/banner_v2_en.png" alt="Sophon-Realtime v2: the open voice model that thinks while it talks" width="880">
</p>

<p align="center">
  <b>English</b> &nbsp;|&nbsp; <a href="README_CN.md">中文</a>
</p>

<h1 align="center">Thinks while it talks.</h1>

<p align="center">
  <b>Sophon-Realtime v2 is an open full-duplex voice model. It starts talking half a second after you stop, while a parallel thinking stream keeps reasoning and steers every sentence. 29B, one GPU, Apache-2.0.</b>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2"><b>Try it in your browser</b></a> (watch its thinking live) ·
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B">Weights</a> ·
  <a href="#quick-start">Run it yourself</a> ·
  <a href="https://arxiv.org/abs/2612.12517">Paper</a>
</p>

<p align="center">
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20v2--29B-Hugging%20Face-yellow" alt="v2-29B on Hugging Face"></a>
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-4bit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%204bit-Hugging%20Face-yellow" alt="v2-29B-4bit on Hugging Face"></a>
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Mac%20(MLX)-Hugging%20Face-yellow" alt="v2-29B-MLX on Hugging Face"></a>
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20GGUF%20(llama.cpp)-Hugging%20Face-yellow" alt="v2-29B-GGUF on Hugging Face"></a>
  <a href="https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B"><img src="https://img.shields.io/badge/v2--29B-ModelScope-624aff" alt="v2-29B on ModelScope"></a>
  <a href="https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Try%20it-Hugging%20Face%20Spaces-22D3A6" alt="Try it on Hugging Face Spaces"></a>
  <a href="https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2"><img src="https://img.shields.io/badge/Try%20it-ModelScope-22D3A6" alt="Try it on ModelScope"></a>
  <a href="https://arxiv.org/abs/2612.12517"><img src="https://img.shields.io/badge/arXiv-2612.12517-b31b1b" alt="arXiv 2612.12517"></a>
  <a href="https://paperswithcode.co/paper/2612.12517"><img src="https://img.shields.io/badge/Papers%20with%20Code-2612.12517-21cbce" alt="Papers with Code"></a>
  <a href="https://arxiv.org/abs/2612.14317"><img src="https://img.shields.io/badge/arXiv-2612.14317-b31b1b" alt="arXiv 2612.14317"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0"></a>
</p>

## Demo

A live podcast-style interview: eight questions, answered as they come. The purple lane at the bottom is the thinking stream, shown at the moment it happened; the orange lane is the voice.

<p align="center">
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B/resolve/main/assets/Sophon-Realtime-v2_demo_en.mp4"><img src="docs/assets/v2/demo_poster_en.png" width="820" alt="Watch the Sophon-Realtime v2 demo (3 min)"></a>
</p>

## Highlights

- 🏆 **97.1 on Big Bench Audio: #1 among open full-duplex models, ahead of every OpenAI realtime voice model.** GPT-Realtime-2 (High) 96.6 · GPT-Realtime-2.1 (High) 95.8 · GPT-Live-1 90.1 · best open full-duplex model before v2 86.0 · Sophon-Realtime v1 81.8.
- 👂 **51.5 on paralinguistic understanding: state of the art, again.** GPT-audio-1.5 40.9 · GPT-Realtime-2.1 35.6. Intonation 91.9, word stress 96.0.
- ⚡ **As fast as 0.25 s** from the end of your sentence to its first word. It **never** takes over when you just say "mm-hm" (v1: 34.5%). Stops for **100%** of interruptions.
- 🛠️ **49%** tool-calling Pass@1 on Full-Duplex-Bench v3 (v1: 43%). Full-Duplex-Bench v1.0 **98.2** (v1: 84.3).
- 💻 **29B on one GPU.** 80 GB full precision · 32 GB 4-bit · Apple-silicon Mac (~23 GB). Apache-2.0.

<p align="center">
  <img src="docs/assets/v2/bba_en.png" width="100%" alt="Big Bench Audio: Sophon-Realtime v2 97.1, ahead of every OpenAI realtime voice model">
</p>
<p align="center">
  <img src="docs/assets/v2/v1v2_en.png" width="100%" alt="v1 to v2: Full-Duplex-Bench 84.3 to 98.2, mm-hm cut-ins 34.5% to 0%, tool calling 43% to 49%, VoiceBench BBH 77.5 to 88.5">
</p>

## Benchmarks

| | **Sophon-Realtime v2** | best OpenAI voice model | Sophon-Realtime v1 |
|---|---:|---:|---:|
| Big Bench Audio (spoken answers) | **97.1** | 96.6 (GPT-Realtime-2 High) | 81.8 |
| Paralinguistic understanding, 11 public datasets | **51.5** | 40.9 (GPT-audio-1.5) | 50.2 |
| Full-Duplex-Bench v1.0, mean of four tasks | **98.2** | | 84.3 |
| Takes over when you only say "mm-hm" (lower is better) | **0%** | | 34.5% |
| Takes over when you only pause, real / synthetic (lower is better) | **3.2% / 0%** | | 35.2% / 22.6% |
| Stops and responds when interrupted | **100%** | | 97.5% |
| Tool calling, Full-Duplex-Bench v3 Pass@1 | **49%** | | 43% |
| VoiceBench BBH / MMSU / OpenBookQA | **88.5 / 82.3 / 93.6** | | 77.5 / 74.4 / 92.1 |
| You stop → it starts talking (fastest, one H100) | **0.25 s** | | |

<sub>Self-run on one H100 with thinking and voice on the same GPU. Big Bench Audio: questions streamed in real time, the model decides when to talk, the spoken reply is transcribed and judged by GPT-4.1; release configuration, all 1,000 questions. Other models' Big Bench Audio scores from the Artificial Analysis speech-to-speech leaderboard. Paralinguistics: same prompts and option rotation for every model. Full-Duplex-Bench: official scripts and window rule.</sub>

<details><summary>Notes on v2</summary>

- Before a conclusion it sometimes says a short filler ("Hold on, let me check that") while the thought finishes.
- On long questions with pauses it can start early; keep talking and it folds both parts into one turn.
- The Mac build speaks each sentence in one continuous voice; first sound about 1.1 s after a short question (M1 Ultra).

</details>

## Everything it can do

One model, the whole voice stack. All of it runs in the [Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2) today.

| | | |
|---|---|---|
| 🧠 [**Thinks while it talks**](#thinks-while-it-talks) | 👂 [**Hears how you say it**](#hears-how-you-say-it) | 👀 [**Sees**](#sees) |
| 🎙️ [**Clones any voice**](#zero-shot-voice-cloning) | 🛠️ [**Calls your tools · Live mode**](#live-mode-openai-gpt-live-compatible) | 🎭 [**Any character · persona harness · SillyTavern**](#any-character) |
| 🌍 [**14 languages**](#languages) | 🔌 [**LiveKit · Pipecat · SillyTavern · OpenClaw**](#integrations) | 📞 [**Call it: +1 650-547-4466**](#try-it-anywhere) |

### Thinks while it talks

It answers right away while a parallel thinking stream reasons and steers every sentence. Stream the thought to your app next to the voice:

<p align="center">
  <img src="docs/assets/v2/think_demo.gif" width="100%" alt="Live recording: Sophon answers a logic puzzle while its thinking stream (purple lane, right panel) runs in parallel">
</p>

```python
await ws.send(json.dumps({"type": "session.update", "session": {"extra_body": {"thought_events": True}}}))
# alongside the audio: {"type": "thought.delta", "delta": "..."} … {"type": "thought.done"}
```

### Hears how you say it

Audio goes straight into the model, no speech-to-text step: tone, emotion, which word you stress, pauses, laughs, sighs. Paralinguistic understanding 51.5, state of the art.

<p align="center">
  <img src="docs/assets/v2/paraling_en.png" width="100%" alt="Paralinguistic understanding: DuplexJev v2.0 (Sophon v2) 51.5, GPT-audio-1.5 40.9, GPT-Realtime-2.1 35.6">
</p>

### Sees

Show it a picture or turn on the camera and talk about what it sees, with the same think-while-talking:

<p align="center">
  <img src="docs/assets/v2/vision_demo_en.png" width="100%" alt="A real exchange: Sophon v2 reads a chart from a picture and answers by voice">
</p>

```python
await ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64_jpeg}))
# camera: about one frame per second as "video_frames": [base64_jpeg] inside input_audio_buffer.append
```

### Zero-shot voice cloning

Give Sophon a few seconds of someone's voice and it talks to you in that voice, in real time. No fine-tuning, no restart, one GPU. Try it with v2 in the Space now: upload a 3–10 s clip. Self-hosted, it works in every build of the family (v2 since the 12-09 update).

https://github.com/user-attachments/assets/7f0627b0-fae4-4633-b412-88cb24942ab8

```bash
pip install -U "sophon-realtime[trt]"
sophon-realtime download --source modelscope   # or Hugging Face (default)
cp alice.wav model/voices/                      # 3-10 s, one speaker
sophon-realtime serve                           # then set "voice": "alice"
```

New, replaced and deleted voices take effect on the next request. Barge-in, backchannels and laughs still work in a cloned voice, and a voice cloned from one language can speak another. Everything stays on your server ([details](tag/README.md#zero-shot-voice-cloning)). The video also shows [Live mode](live/README.md): Sophon hands lookups (weather, news) to your own backend, keeps talking, then says the answer.

**Please only clone your own voice or voices you have permission to use. Do not use it to impersonate anyone or to deceive.**

<details>
<summary>Chinese-subtitled version</summary>

https://github.com/user-attachments/assets/74bd6096-b6fc-4433-a1d7-d3e967107193

</details>

### Live mode (OpenAI GPT-Live compatible)

**v2 calls your tools itself** and keeps talking while they run: Full-Duplex-Bench v3 tool calling Pass@1 **49%** (v1: 43%). Tool calling and Live mode already power our production voice agents.

**What it is.** Live mode lets Sophon be the voice of an agent while your own system does the work. [`live/`](live/README.md) is a small gateway that speaks the OpenAI GPT-Live protocol in front of a 32B Tag or Flash engine, so an app written for GPT-Live switches to Sophon by changing only the URL and key. The same gateway also serves an OpenAI Realtime endpoint, for LiveKit and Pipecat agents.

**How it works.**

1. Sophon listens, decides when it is its turn and talks, as in a normal call.
2. When a request needs a lookup or an action (time, weather, news, memory, device control), it says a short line such as "Let me check that" and sends a `session.delegation.created` event with the task to **your** backend.
3. It keeps the conversation going while your backend works. The caller can still talk or interrupt.
4. Your backend replies with `session.commentary.append`, and Sophon says the result in its own words. `session.thinking.append` adds background context that is not read out.

```
your app (GPT-Live client) ──audio──▶ live gateway ──▶ Sophon engine (Tag / Flash)
                           ◀──voice──┘      │
your backend ◀── delegation.created ────────┘
             ──── commentary.append ──▶ Sophon speaks the result
```

Optionally, set `SOPHON_LIVE_BACKEND` to an OpenAI-compatible model and the gateway answers delegations itself: Sophon stays on the line and a larger model reasons and calls tools in the back office. With DeepSeek V4 Pro as the back office, Big Bench Audio rises from 81.2 to about 83.

**Try it.** Start a 32B engine as usual, then the gateway next to it (same Python environment, no extra install):

```bash
cd sophon-realtime/tag && GPU=0 PORT=8000 bash start.sh                  # or flash/
cd ../live && BUILD=tag PORT=8000 LIVE_PORT=8780 bash start_live.sh
```

- **In the browser:** open `http://HOST:8780/`. Talk into the microphone, ask for the weather or the time, and watch the delegation cards, the demo backend's answers and the protocol log.
- **Automated check:** `python live_test.py --url ws://HOST:8780/v1/live/sessions` plays 14 recorded questions (7 that should be delegated, 7 that should not) against a mock backend and prints what was delegated and the time to first audio. On one H100 both engines delegated and answered all 7 lookups; first audio is about 0.3–0.6 s for direct answers and 0.6–0.8 s when delegating.
- **Your own client:** connect to `ws://HOST:8780/v1/live/sessions` (GPT-Live) or `ws://HOST:8780/v1/realtime` (OpenAI Realtime, function calling).

**With v2.** The v2 open package (29B and 4-bit) has both. Tool calling works on the v2 gateway itself (OpenAI Realtime function calling, and `tools` in chat completions): with tools declared it says nothing until the model has decided, says one short line while the tool runs, and answers from the result in a new response. `bash serve.sh --live` also starts this Live gateway in front of it on port P+3 (GPT-Live at `/v1/live/sessions`, OpenAI Realtime at `/v1/realtime`). Details on the [model card](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B#talking-to-it).

In the v1 family, Live mode needs a 32B build: the 4B builds do not delegate yet. Protocol coverage, keys, the `say` extension, framework examples and limits: [live/README.md](live/README.md).

### Any character

Four ways to give it a character, from one line of text to a full persona with memory:

- **Ready-made, in the Space.** Pick a character (Sophon, Sun Wukong, Sherlock Holmes, Seraphina); each comes with its own personality and voice.
- **Your own, in one line.** Put the character in `session.update` → `instructions`. Thinking while talking, hearing and seeing all keep working in character.
- **Persona harness: a character that remembers and gets things done.** Our hosted character platform, already running voice products for device makers:
  - **Characters**: templates with persona, speaking style and emotion system; one character per user or device.
  - **Long-term memory**: it remembers people, preferences and past conversations across sessions.
  - **A back office that does the real work**: weather, news, search, skills, and your own device tools (MCP), handed off while the voice keeps talking.
  - **Devices**: a full-duplex TCP / WebSocket protocol with audio, text, images and camera frames; connect with `engine=v2` and Sophon v2 is the voice in front.
  - [Docs](https://api.adventists.ai/console/docs/harness?lang=en) · [Runnable examples](https://github.com/adventists-ai/realtime-device-examples) · [Console](https://api.adventists.ai/console/)
- **SillyTavern.** [sophon-sillytavern](https://github.com/adventists-ai/sophon-sillytavern) turns your character cards into full-duplex voice calls: it hears you directly, answers in under a second, and you can talk over it. Use your own server or our API (3 free hours); give each character its own cloned voice.

Want it to be truly yours? [Fine-tune it](#fine-tuning).

### Fine-tuning

Adapt the brain (persona, tone, domain knowledge, tool use) with LoRA in [ms-swift](https://github.com/modelscope/ms-swift): the 32B brain on one 80 GB GPU, the 4B brain on one 24 GB GPU (about 12 GB in training; merge on CPU). The voice, expressive sound tags and turn-taking are kept. See [finetune/](finetune/README.md).

### Languages

Talk to it in your own language. Sophon-Realtime listens and answers in the language you speak.

**v2, live check (Dec 8):** we asked v2 one question each in Japanese, Korean, German, French, Spanish, Russian, Italian, Portuguese, Vietnamese, Thai, Arabic and Cantonese. It understood and answered all twelve correctly, and replied fully in the asker's language in Korean, French, Russian, Italian, Portuguese, Vietnamese and Arabic. With Chinese and English, that is 14 languages.

By language:

| Language | Status |
|---|---|
| Chinese, English | Fully supported |
| Italian, German, Spanish, French, Portuguese | Ready for conversation: clear speech, 80–92% of basic questions answered correctly, multi-turn quality close to English |
| Japanese | Everyday conversation on the Flash builds (32B and 4B) and on 4B-E2E |
| Russian | Flash build and v2 |
| Korean | v2, full replies in Korean |
| Vietnamese, Arabic | v2, full replies in the language |

<sub>Internal tests, November 2026: 15 languages × 20 spoken questions, plus multi-turn dialogues from Omnilingua-AudioMC in 8 languages (Portuguese not included). Japanese re-tested in December 2026 with 90 spoken questions on each build. Japanese is a priority language for us, and upcoming releases will keep improving it.</sub>

### Integrations

- **[LiveKit Agents and Pipecat](docs/frameworks.md)**: Sophon-Realtime as the realtime model of your agent, in Realtime mode (`livekit-plugins-sophon`, or Pipecat's OpenAI Realtime service) or Live mode (GPT-Live with client delegation). Measured: the frameworks add about 0.05 s.
- **[SillyTavern](https://github.com/adventists-ai/sophon-sillytavern)**: full-duplex voice calls with your character. Install from SillyTavern → Extensions → Install extension; point it at your own Sophon-Realtime server or the API.
- **[OpenClaw Talk](docs/openclaw.md)**: Sophon as the realtime voice of [OpenClaw](https://github.com/openclaw/openclaw). Talk to it from OpenClaw's browser client or iOS app. When a question needs your calendar, mail, files or the web, Sophon hands it to OpenClaw's agent and speaks the answer. Today: the v1 32B on an Apple-silicon Mac (32 GB or more), tested end to end with real Talk sessions; v2 and the GPU builds are next. Guide written and tested by [@brandonulrich](https://github.com/brandonulrich).

### Try it anywhere

- **Browser:** the [Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2), no GPU, no sign-up (also on [ModelScope](https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2)).
- **Phone:** +1 650-547-4466, answered by v2.
- **API:** [api.adventists.ai/console](https://api.adventists.ai/console/), OpenAI Realtime events, 3 free hours.

<sub>Vision, voice cloning, tool calling and Live mode are all in the v2 open package (12-09 update; `bash serve.sh --live` for Live mode).</sub>

## News

- **2026-12-10 · Second paper on arXiv:** *Easy to Reconstruct, Hard to Generate*, which speech target a voice model should write. [arXiv:2612.14317](https://arxiv.org/abs/2612.14317)
- **2026-12-09 · Technical report on arXiv:** *Speak Early, Commit Late*, how v2 thinks while it talks. [arXiv:2612.12517](https://arxiv.org/abs/2612.12517)
- **2026-12-08 · Sophon-Realtime v2:** thinks while it talks, 97.1 on Big Bench Audio, sees, clones voices, calls your tools; one GPU. [Try it](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2) · [Demo video](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B/resolve/main/assets/Sophon-Realtime-v2_demo_en.mp4)
- **2026-12-08 · Call v2:** +1 650-547-4466, the phone line now answers with v2.
- **2026-12-01 · Same exam, four open models:** the 4B leads Haru-4B, PersonaPlex-7B and Moshi on every test. [Results](bench/compare_4b/README.md)
- **2026-11-30 · LiveKit and Pipecat:** use Sophon as your agent's voice, about 0.05 s added. [Guide](docs/frameworks.md)
- **2026-11-29 · Fine-tune the 4B** on one GPU (~12 GB). [Guide](finetune/README.md#7-4b-builds-sophon-realtime-4b-tag---flash---e2e)

<details><summary>Older news</summary>

- **2026-11-24 · Try it in your browser**, no GPU, no sign-up. [Hugging Face Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime)
- **2026-11-30 · Call it:** +1 650-547-4466, just dial and talk (v1).
- **2026-11-19 · SillyTavern plugin:** call your character in real time. [sophon-sillytavern](https://github.com/adventists-ai/sophon-sillytavern)
- **2026-11-18 · v1.5:** the 4B on a 24 GB GPU (4-bit) or a 16 GB Mac. [Details](#smaller-machines)
- **2026-11-16 · v1.4: Sophon-Realtime 4B**, Tag, Flash and E2E on one consumer GPU. [Details](#4b-builds)
- **2026-11-14 · Hosted API**, OpenAI Realtime compatible, 3 free hours. [Console](https://api.adventists.ai/console/)
- **2026-11-13 · Mac:** runs locally on Apple silicon with MLX. [mac/](mac/README.md)
- **2026-11-13 · v1.2:** long replies spoken to the end; Flash-4bit for one 32 GB GPU. [Release notes](https://github.com/adventists-ai/sophon-realtime/releases/tag/v1.2.0)
- **2026-11-11 · v1.1: zero-shot voice cloning** from a few seconds of audio. [Demo](#zero-shot-voice-cloning)
- **2026-11-11 · E2E** becomes a full build on one GPU, first audio in about 0.25 s. [Details](#e2e)
- **2026-11-09 · Online demo and Live mode** (OpenAI GPT-Live compatible). [Live mode](#live-mode-openai-gpt-live-compatible)
- **2026-11-08 · v1.0:** first open-source release of Tag, Flash and E2E.

</details>

Every release, including fixes: [CHANGELOG](CHANGELOG.md) · [GitHub Releases](https://github.com/adventists-ai/sophon-realtime/releases)

## How it works

One 27B model listens, decides when you have finished, thinks and speaks. The speaker is free to talk but not free to commit: it opens right away and holds any verdict or number until the reasoning has it. We call this **speak early, commit late**.

<details>
<summary><b>Click to open: architecture, the five rules, pacing, a controlled comparison, what did not work, and fine-tuning notes</b></summary>

<br>

### One brain, three roles

![One brain, three roles](docs/assets/v2/how/arch_en.png)

- **Turn judge.** No voice-activity detector decides when you are done. The model itself classifies your audio as finished, still talking, back-channel or hesitating, and keeps listening while it talks, so it tells a barge-in from an "mm-hm".
- **Thinking stream.** Reasons straight from the audio (no ASR), starting at your pause, before the turn is confirmed. Small talk gets a short thought; a logic puzzle gets a long one.
- **Speaking stream.** Reads the latest reasoning before every clause.
- **Voice.** Text flows into Sophon-TTS-Flash (1.7B) character by character, so a reply is one continuous utterance. First sound comes about 0.1 s after the turn decision.

### One reply, step by step

![One reply, step by step](docs/assets/v2/how/timeline_en.png)

Running the two streams side by side is easy; making them cooperate is the hard part. Side by side, the speaker commits before the reasoning has arrived: 87% on Big Bench Audio, against 97.5% for the same weights when they think first. Five rules close the gap: think from the pause, never wait to start speaking, speak from what has arrived, commit only after thinking, and judge only what is heard.

### Pacing

![Pacing](docs/assets/v2/how/pacing_en.png)

A language model writes a ten-word clause in a fraction of a second; the voice needs three to four seconds to say it. So the next clause is written only when less than 1.2 s of audio is left to play. Writing is held to the speed of speech, and the whole reply becomes thinking time: in 92% of replies the speaker had seen the complete reasoning before its final clause.

### Same model, five ways to answer

![Controlled comparison](docs/assets/v2/how/controlled_en.png)

Same weights, same GPU, same 1,000 questions; only the answering strategy changes. Answering directly scores 52.7%. Thinking while speaking without a commitment policy retracts an answer in 11.6% of replies; v2 retracts in 2.2%. Against think-first answering the accuracy difference is not statistically significant, but the user hears v2 after 1.2 s instead of 5.6 s of silence.

### How we got here

![How we got here](docs/assets/v2/how/road_en.png)

### Fine-tuning notes

![Fine-tuning notes](docs/assets/v2/how/finetune_en.png)

If you adapt the model, keep each training sample's reasoning consistent with its answer, and mix in trajectories of the whole system on reasoning questions as replay. Samples whose answer contradicts their reasoning teach the speaker to ignore the reasoning.

### Serving

The brain runs on plain vLLM, the voice on vLLM-Omni, and a small gateway orchestrates both behind an OpenAI-Realtime-style WebSocket. One command starts all three.

All figures come from the Sophon-Realtime v2 technical report, [*Speak Early, Commit Late*](https://arxiv.org/abs/2612.12517) (Big Bench Audio, judged on the spoken audio). The controlled comparison is a separate run from the headline score.

</details>

## Quick start

**No GPU?** Talk to it in the [Hugging Face Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2) or on [ModelScope](https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2), or use the hosted API: sign up at [api.adventists.ai/console](https://api.adventists.ai/console/), then connect to `wss://api.adventists.ai/sophon/v1/realtime?model=sophon-realtime-v2` (OpenAI Realtime events).

**One 80 GB GPU** (Linux, Python 3.12):

```bash
hf download adventists-ai/Sophon-Realtime-v2-29B --local-dir Sophon-Realtime-v2-29B
#   or: modelscope download --model AdventistsAI/Sophon-Realtime-v2-29B --local_dir Sophon-Realtime-v2-29B
cd Sophon-Realtime-v2-29B
uv venv --python 3.12 venv && source venv/bin/activate
uv pip install vllm==0.30.0 --torch-backend=auto
uv pip install vllm-omni==0.30.0
uv pip install duplexjev-vllm==0.6.0 aiohttp numpy
uv pip install "nvidia-cuda-nvcc==13.2.*"     # keep the CUDA compiler at 13.2 (a newer one breaks the speech model's kernel build)
bash serve.sh --gpu 0 --port 8000          # add --live for Live mode (port 8003)
```

When it prints `Sophon-Realtime v2 is ready: ws://0.0.0.0:8000/v1/realtime`, connect any OpenAI-Realtime-style client, or run `python client_example.py question.wav`. Start-up takes 3–5 minutes and warms up on its own. `--tts-gpu 1` puts the voice on a second GPU for faster first audio.

**One 32 GB GPU:** the same steps with `Sophon-Realtime-v2-29B-4bit`. `serve.sh` sees the 4-bit weights and picks small-memory settings (about 27 GB in use).

**Mac** (Apple silicon, about 23 GB of memory; its own MLX engine):

```bash
hf download adventists-ai/Sophon-Realtime-v2-29B-MLX --local-dir sophon-v2-mlx
cd sophon-v2-mlx
uv venv --python 3.12 venv && source venv/bin/activate
uv pip install mlx==0.32.5 mlx-lm==0.32.2 mlx-audio==0.6.9 mlx-whisper transformers soundfile numpy scipy sounddevice livekit
python live.py              # English; --lang zh for Chinese; add --no-aec with headphones
```

**llama.cpp (GGUF)**, CUDA or Metal: apply our patch to llama.cpp, then `serve.sh` starts two `llama-server`s and the full-duplex engine. Steps on the [GGUF card](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF).

## Builds

| build | runs on | first audio | notes |
|---|---|---|---|
| [**Sophon-Realtime-v2-29B**](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) | one 80 GB GPU | about 0.5 s | full precision, the numbers above |
| [**Sophon-Realtime-v2-29B-4bit**](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-4bit) | one 32 GB GPU | about 1 s | 4-bit brain and voice |
| [**Sophon-Realtime-v2-29B-MLX**](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX) | Apple-silicon Mac, ~23 GB | about 1 s | own MLX engine; full duplex with barge-in and echo cancellation |
| [**Sophon-Realtime-v2-29B-GGUF**](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF) | one GPU (CUDA, ~33 GB) or a Mac (Metal, ~36 GB) | about 1.5 s on a GPU | llama.cpp with our patch; Q4_K_M or Q8_0 brain |

All four on [ModelScope](https://www.modelscope.cn/collections/AdventistsAI/Sophon-Realtime) too, under the same names.

## More of the family: Tag, Flash, E2E, 4B

The rest of the Sophon-Realtime family: the expressive **Tag** voice that laughs and sighs, **Flash** for 40 users per GPU, **E2E** with the fastest first audio, and 4B builds for a 24 GB GPU or a 16 GB Mac.

<details>
<summary><b>v1 demo, highlights and benchmark charts</b></summary>

### v1 demo

Real conversations with Sophon-Realtime, recorded as they happened: no edits, no speed-up. Turn the sound on.

https://github.com/user-attachments/assets/4d6c74f5-3bbf-4dc2-8b11-f90ff85de4a2

<details>
<summary>Chinese demo</summary>

https://github.com/user-attachments/assets/1d9442ef-84b0-45a3-acd4-2d05a9562397

</details>

### v1 highlights

- **VoiceBench 82.8 and Big Bench Audio 81.8%: the strongest brain among open full-duplex models.** #1 among open full-duplex models on both; level with GPT-4o-mini-Audio on VoiceBench. All three builds share this brain.
- **Paralinguistic understanding 48.6, #1 overall: it hears your tone.** Ahead of Gemini 3.8 Flash (46.9) and Qwen3-Omni (44.6) on LISTEN, StressTest and MSPB. It hears emotion, emphasis, sarcasm, laughter and sighs straight from your voice. Its ears are [DuplexJev](https://github.com/adventists-ai/duplexjev), our open speech-decision model.
- **NVV-SuperBench 0.86 (Chinese) and 0.80 (English) with the Tag build: it speaks with tone.** The model decides from the conversation when to laugh, sigh, breathe or clear its throat, and the voice performs it instead of reading the tag aloud.
- **Speaks your language: Chinese, English and five European languages, with more on the way.** Italian, German, Spanish, French and Portuguese work out of the box, Japanese runs on Flash and 4B-E2E, Russian on Flash, and Korean is next. See [Languages](#languages).
- **Full-Duplex-Bench v1.0 turn-taking 97.3 (32B) and 96.3–98.6 (4B builds): #1 among open models, level with closed GPT-Realtime (96.0).** It waits through your pauses, takes its turn on time and stops when you cut in (PersonaPlex 68.7, Haru-4B 64.7, Moshi 49.4). The 4B builds run on one consumer GPU or a Mac.
- **Fast, and faster than at launch: first audio in about 0.22 s with Flash and 0.25 s with E2E.** It listens the whole time you talk and drafts its reply as you go. When you cut in, it stops and answers your new question. It stays fast under load: 40 users on one GPU still get first audio in about 0.33 s (Flash).
- **Full-Duplex-Bench v3 tool calling: Pass@1 48%, ahead of Grok (43%), with a 100% response rate: it gets work done.** [Live mode](live/README.md) lets it work together with a larger backend model, and it is compatible with the OpenAI GPT-Live interface format. Every reply comes with an auditable transcript.
- **One 80 GB GPU for every build, one command.** Tag and Flash are served by vLLM-Omni; up to 16 (Tag, E2E) or 40 (Flash) concurrent users per GPU. Native support is being upstreamed into vLLM-Omni ([#11149](https://github.com/vllm-project/vllm-omni/pull/11149), in review); in our tests it is as fast or faster. Apache-2.0 code and weights, free for commercial use.

<p align="center">
  <img src="docs/assets/bench/scorecard_en.png" width="100%" alt="Sophon-Realtime benchmark scorecard">
</p>

<details>
<summary>All benchmark charts</summary>

<p align="center">
  <img src="docs/assets/bench/fdb1_turn_en.png" width="100%" alt="Full-Duplex-Bench v1.0 turn-taking, open models">
  <img src="docs/assets/bench/voicebench_en.png" width="100%" alt="VoiceBench overall, full-duplex models">
</p>
<p align="center">
  <img src="docs/assets/bench/bba_en.png" width="100%" alt="Big Bench Audio">
  <img src="docs/assets/bench/fdb3_en.png" width="100%" alt="Full-Duplex-Bench v3 tool use, Pass@1">
</p>
<p align="center">
  <img src="docs/assets/bench/paraling_en.png" width="100%" alt="Paralinguistic understanding, public benchmarks combined">
</p>
<p align="center">
  <img src="docs/assets/bench/nvv3_en.png" width="100%" alt="NVV-SuperBench, non-verbal sounds in speech, three builds">
</p>

</details>

<sub>Self-run unless noted. Full-Duplex-Bench v1.0: mean of the two pause-handling sets, smooth turn-taking and user interruption, official scripts and the official rule that only speech inside the test window counts (since 2026-11-27; our earlier scorer also counted words spoken after the window and gave lower numbers, e.g. 32B 94.0, 4B-Tag 94.3); Haru-4B self-run with its own server and default character card, other models from the FDB official table. VoiceBench: official evaluators with a gpt-4o-mini judge; AlpacaEval on the standard 199-question subset. Big Bench Audio: GPT-4.1 judges the transcript of the spoken answer; other models from Artificial Analysis. Full-Duplex-Bench v3: best of several runs; other systems from the FDB v3 paper (Apr 2026). Paralinguistic understanding: same prompts and option rotation for every model. NVV-SuperBench: official prompts and metric, 50 items per class per language, Gemini 3 Flash judge; the three builds speak the same tagged reply texts in the Chelsie voice. Latency and concurrency: one H100 80 GB, users arriving within 10 s.</sub>

</details>

<details>
<summary><b>Quick start and builds: Tag, Flash, E2E, 4B</b></summary>

### Quick start (v1)

**No GPU?** Use the hosted API: sign up at [api.adventists.ai/console](https://api.adventists.ai/console/) and get 3 hours of free voice chat (counted on Flash). It speaks the OpenAI Realtime protocol at `wss://api.adventists.ai/sophon/v1/realtime` (HTTP: `https://api.adventists.ai/sophon/v1`); set `model` to `sophon-realtime-tag`, `sophon-realtime-flash` or `sophon-realtime-e2e`. A complete Python example is in the [API docs](https://api.adventists.ai/console/docs).

**Quickest** (Tag build, one 80 GB GPU):

```bash
pip install "sophon-realtime[trt]"   # Python 3.12, Linux, CUDA 13; installs vLLM-Omni, the Tag plugin and TensorRT
sophon-realtime serve           # downloads Sophon-Realtime-32B-Tag (~42 GB) on first run, then serves on port 8000
```

> **Keep the `[trt]`.** Without TensorRT the voice runs in plain PyTorch and is about 3× slower under load (16 users: first audio ~2.4 s
> instead of ~0.75 s, with 1–1.5 s of stutter). `sophon-realtime serve` now warns at start-up when TensorRT is missing.

**4B on one 24 GB GPU** (Flash-4B, uses about 21 GB):

```bash
git clone https://github.com/adventists-ai/sophon-realtime && cd sophon-realtime/flash
bash install.sh
modelscope download --model AdventistsAI/Sophon-Realtime-4B-Flash --local_dir ./model   # or: hf download adventists-ai/Sophon-Realtime-4B-Flash --local-dir ./model
GPU=0 PORT=8000 bash start.sh   # sees the 4B model and picks its config
python client_example.py --wav my_question.wav --lang en --voice chelsie
```

**Mac** (Apple silicon, 36 GB+ unified memory recommended; runs locally with MLX; 16 GB Macs: the 4B build, `SIZE=4B bash mac/install.sh`):

```bash
cd sophon-realtime && bash mac/install.sh   # environment + Sophon-Realtime-32B-Flash-4bit-MLX (~24 GB)
~/sophon-mac/sophon --lang en               # talk through your microphone
```

Details: [mac/README.md](mac/README.md).

<details>
<summary>One-command scripts (Tag, Flash; isolated environment)</summary>

**Tag** (one 80 GB GPU):

```bash
git clone https://github.com/adventists-ai/sophon-realtime && cd sophon-realtime/tag
bash install.sh                 # venv + vLLM-Omni + plugin, downloads the weights (~45 GB)
GPU=0 PORT=8000 bash start.sh
python client_example.py --wav my_question.wav --lang en
```

**Flash** (one 80 GB GPU):

```bash
cd sophon-realtime/flash
bash install.sh
modelscope download --model AdventistsAI/Sophon-Realtime-32B-Flash --local_dir ./model   # or: hf download adventists-ai/Sophon-Realtime-32B-Flash --local-dir ./model
GPU=0 PORT=8000 bash start.sh
python client_example.py --wav my_question.wav --lang en --voice chelsie
```

Both serve `ws://HOST:PORT/v1/realtime` (full duplex, OpenAI-Realtime-style) and `POST /v1/chat/completions` (audio in, text + audio out). Details: [tag/README.md](tag/README.md) · [flash/README.md](flash/README.md).

</details>

### v1 builds

One brain, three ways to turn its reply into sound: **Tag** (the most expressive voice), **Flash** (the fastest, up to 40 users per GPU) and **E2E** (fast and expressive, our own engine). Each comes with a 32B brain (one 80 GB GPU) or a 4B brain (one 24–32 GB GPU, or a 16 GB Mac). Not sure? Start with Tag on a big GPU, or Flash-4B on a consumer GPU.

<details>
<summary>Compare the builds: Tag, Flash, E2E, 4B and smaller machines</summary>

#### Three builds, one brain

All three builds share the same brain: one 32B model that listens to your voice, decides when you have finished, and writes the reply. They differ only in **how the reply becomes sound**.

| | **Tag** (recommended) | **Flash** | **E2E** |
|---|---|---|---|
| How it speaks | The brain writes the reply with sound tags (`[laughter]`, `[sigh]`, `<strong>…</strong>` …); an expressive speech model performs them | Same tagged reply, spoken by a lighter, faster speech model (one forward pass per 80 ms frame) | No speech-token model: a compact talker (about 350M parameters) reads the tagged reply as it is written and generates continuous voice vectors directly; a decoder turns them into sound |
| Best for | Expressive voice: companions, characters, demos | Speed and scale: customer service, in-car, many users per GPU | Expressive voice with the fastest first audio; our own engine, easy to modify |
| Non-verbal sounds (NVV-SuperBench, en / zh) | **0.80 / 0.86** | 0.63 / 0.77 | 0.75 / 0.85 |
| First audio, one user | ~0.45 s | **0.22 s** | **~0.25 s** |
| Users per 80 GB GPU (recommended) | 16 | **40** | 16 |
| Zero-shot voice cloning | **yes**, from a 3–10 s clip ([how](tag/README.md#zero-shot-voice-cloning)) | **yes**, from a 3–10 s clip ([how](flash/README.md#zero-shot-voice-cloning)) | **yes**, from a 5–12 s clip ([how](e2e/README.md#zero-shot-voice-cloning-new-in-130)) |
| GPUs | **1** × 80 GB | **1** × 80 GB | **1** × 80 GB |
| Serving | vLLM-Omni, one command | vLLM-Omni, one command | own engine or vLLM-Omni, one command |
| Weights | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-v1) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Tag) | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Flash) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Flash) | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-E2E) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-E2E) |
| Code | [`tag/`](tag/README.md) | [`flash/`](flash/README.md) | own engine: [`docs/deploy.md`](docs/deploy.md) · vLLM-Omni: [`e2e/`](e2e/README.md) |

**Which one?** Start with **Tag** if you want the voice to act. Pick **Flash** if the number of users per GPU matters most. Pick **E2E** for the fastest first audio with a voice that still laughs and sighs. Tag and Flash share the same APIs, so you can switch later; E2E runs on its own engine or, since 1.1.4, on vLLM-Omni with the same APIs as Tag and Flash.

##### 4B builds

The same three builds with a 4B brain ([DuplexJev-4B-Para](https://huggingface.co/adventists-ai/DuplexJev-4B-Para) with a tag-writing adapter), for one consumer GPU. The speech stages and voices are the same as in the 32B builds; there is no image input.

| | **Tag-4B** | **Flash-4B** | **E2E-4B** |
|---|---|---|---|
| GPU | one 32 GB (uses ~27 GB) | one 24 GB (uses ~21 GB) | one 32 GB (uses ~31 GB) |
| Full-Duplex-Bench v1.0 (4-task avg; 32B: 97.3) | 98.2 | 96.3 | 98.6 |
| First audio, one user (RTX PRO 6000) | 0.40 s | 0.21 s | 0.31 s |
| Install | `SIZE=4B bash install.sh` | `bash install.sh` + [weights](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Flash) | `SIZE=4B bash install.sh` |
| Weights | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Tag) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Tag) | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Flash) | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-E2E) |

The 4B brain keeps the conversation skills (turn-taking, back-channels, barge-in, sound tags at the same rate as the reference data) but knows and reasons much less: VoiceBench 62.4 (32B: 82.8), Big Bench Audio 44.3% (32B: 81.8%). Use it for local demos, companions and characters, and turn-taking research; use 32B or the [hosted API](https://api.adventists.ai/console/) when answers must be right. **The 4B builds do not support tool calling** (it answers instead of calling the tool; see [#20](https://github.com/adventists-ai/sophon-realtime/issues/20)); for tools and Live mode delegation, use a 32B build. `start.sh` sees a 4B model and picks its config.

###### Smaller machines

| | **Tag-4B-W4** | **Mac 4B** (Flash-4B on MLX) |
|---|---|---|
| Runs on | one 24 GB GPU (RTX 4090 / 3090 class; uses ~21 GB) | an Apple silicon Mac with 16 GB or more (uses ~11 GB) |
| What changes | the brain's language model in 4 bits (GPTQ W4A16); speech, sound tags and speed as Tag-4B | the brain's language model in 8 bits; starts speaking 0.3–0.5 s after you stop (M4 Max) |
| Install | `SIZE=4B-W4 bash install.sh` in `tag/` | `SIZE=4B bash mac/install.sh` |
| Weights | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Tag-W4) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Tag-W4) | [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Flash-MLX) |

Both were measured with memory held to the target (an H100 with the 24 GB budget; an M4 Max with MLX capped at what a 16 GB Mac gives the GPU), not yet on a physical 24 GB card or 16 GB Mac: reports are welcome. Comparisons with the full-precision builds are on the model cards.

#### E2E

The E2E build has no speech-token model in the middle. A compact talker (about 350M parameters) reads the brain's tagged reply while it is still being written and generates a stream of continuous voice vectors, about 6.5 frames per second; a 2-step decoder and a vocoder turn them into 24 kHz audio. Laughs, coughs, sighs, breaths and stressed words are produced by the talker itself, as part of the same stream. Everything runs on **one 80 GB GPU** with our own engine: [docs/deploy.md](docs/deploy.md). Weights: [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-E2E) · [ModelScope](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-E2E).

Measured from a fresh install on one H100: first audio for one user in about 0.25 s; 16 users arriving within 10 s get first audio in 0.44 s (median) / 0.56 s (P90) with no reply falling behind playback. NVV-SuperBench: 0.75 (English) / 0.85 (Chinese). Full table in [docs/deploy.md](docs/deploy.md#performance-one-h100-80-gb-measured-from-a-fresh-install). This build speaks Chinese and English with one built-in voice; for voice cloning or more languages use Tag or Flash.

E2E can be served in two ways, with the same weights and the same voice: by our own engine ([docs/deploy.md](docs/deploy.md), the numbers above), or as one vLLM-Omni model like Tag and Flash ([e2e/](e2e/README.md): `/v1/realtime` and `/v1/chat/completions`; first audio about 0.3 s for one user and 0.35 s (median) for 16). Both are measured on an H100. The E2E voice stages run about 2× slower on an RTX PRO 6000 (about 4–8 users per GPU); on such cards use Tag or Flash if you need more users per GPU.

</details>

### How v1 works

- **Listens continuously.** At each pause, the same model decides in a single token whether you've finished, are still talking, are back-channeling or are thinking.
- **Drafts early, speaks on time.** A reply is drafted from your first pause and released the moment the model decides it's its turn. If you keep talking, the draft is dropped before you hear it.
- **Writes how to say it, not just what.** The brain marks where to laugh, sigh, breathe, cough or stress a word. Tag and Flash perform these marks; they are never read aloud.
- **Barge-in.** When you interrupt, it stops and keeps only the part you actually heard in the conversation history.

</details>

## From the same team

- **[DuplexJev](https://github.com/adventists-ai/duplexjev)**: one forward pass of a speech LLM answers every decision a voice agent needs (turn end, interruption, emotion, stress), in 92 ms.

## Citation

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

The paralinguistic results above include [StressTest](https://github.com/slp-rl/StressTest) (sentence stress), which is also part of the training data of our listening model, DuplexJev. If you use those results, please also cite:

```bibtex
@inproceedings{yosha-etal-2026-stresstest,
  title     = {{S}tress{T}est: Can {YOUR} Speech {LM} Handle the Stress?},
  author    = {Yosha, Iddo and Maimon, Gallil and Adi, Yossi},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year      = {2026},
  pages     = {1264--1285},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2026.findings-acl.64/},
  doi       = {10.18653/v1/2026.findings-acl.64}
}
```

## License

[Apache-2.0](LICENSE) for code and weights. See each build's `NOTICE` for third-party components.

<p align="center"><sub>Sophon series · by <a href="https://github.com/adventists-ai">Adventists AI</a></sub></p>

<p align="center">
  <img src="docs/assets/banner_v2_en.png" alt="智子实时语音 Sophon-Realtime v2：边说边想的开源语音模型" width="880">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <b>中文</b>
</p>

<h1 align="center">边说边想，半秒开口</h1>

<p align="center">
  <b>智子实时语音 Sophon-Realtime v2 是一个开源全双工语音模型：你一说完，它半秒内开口；同时一条平行的思考流在后台推理，随时指引它说出的每一句话。29B，一张显卡，Apache-2.0。</b>
</p>

<p align="center">
  <a href="https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2"><b>在线体验</b></a>（实时看到它在想什么）·
  <a href="https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B">下载权重</a> ·
  <a href="#快速上手">自己部署</a> ·
  <a href="https://arxiv.org/abs/2612.12517">论文</a>
</p>

<p align="center">
  <a href="https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B"><img src="https://img.shields.io/badge/v2--29B-ModelScope-624aff" alt="v2-29B 魔搭"></a>
  <a href="https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-4bit"><img src="https://img.shields.io/badge/4bit-ModelScope-624aff" alt="v2-29B-4bit 魔搭"></a>
  <a href="https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-MLX"><img src="https://img.shields.io/badge/Mac%20(MLX)-ModelScope-624aff" alt="v2-29B-MLX 魔搭"></a>
  <a href="https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-GGUF"><img src="https://img.shields.io/badge/GGUF%20(llama.cpp)-ModelScope-624aff" alt="v2-29B-GGUF 魔搭"></a>
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20v2--29B-Hugging%20Face-yellow" alt="v2-29B Hugging Face"></a>
  <a href="https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2"><img src="https://img.shields.io/badge/在线体验-魔搭创空间-22D3A6" alt="魔搭创空间"></a>
  <a href="https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Try%20it-Hugging%20Face%20Spaces-22D3A6" alt="Hugging Face Space"></a>
  <a href="https://arxiv.org/abs/2612.12517"><img src="https://img.shields.io/badge/arXiv-2612.12517-b31b1b" alt="arXiv 2612.12517"></a>
  <a href="https://paperswithcode.co/paper/2612.12517"><img src="https://img.shields.io/badge/Papers%20with%20Code-2612.12517-21cbce" alt="Papers with Code"></a>
  <a href="https://arxiv.org/abs/2612.14317"><img src="https://img.shields.io/badge/arXiv-2612.14317-b31b1b" alt="arXiv 2612.14317"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0"></a>
</p>

## 演示

一场真实的播客式对谈：主持人提了 8 个问题，智子现场作答。底部紫色是思考流，按实际发生的时间显示；橙色是声音。

<p align="center">
  <a href="https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B/resolve/main/assets/Sophon-Realtime-v2_demo_zh.mp4"><img src="docs/assets/v2/demo_poster_en.png" width="820" alt="观看 Sophon-Realtime v2 演示（3 分钟）"></a>
</p>

## 亮点

- 🏆 **语音推理 Big Bench Audio 97.1：开源全双工第一，超越 OpenAI 全系实时语音模型。** GPT-Realtime-2（High）96.6 · GPT-Realtime-2.1（High）95.8 · GPT-Live-1 90.1 · v2 之前开源全双工最好成绩 86.0 · 智子 v1 81.8。
- 👂 **副语言理解 51.5：再次刷新 SOTA。** GPT-audio-1.5 40.9 · GPT-Realtime-2.1 35.6。语调 91.9，重音 96.0。
- ⚡ 你说完到它开口**最快 0.25 秒**。你说「嗯」时**从不**抢话（v1 34.5%）。被打断 **100%** 停下来听。
- 🛠️ Full-Duplex-Bench v3 工具调用 Pass@1 **49%**（v1 43%）。Full-Duplex-Bench v1.0 **98.2**（v1 84.3）。
- 💻 **29B，一张卡。** 满精度 80 GB · 4 位 32 GB · Apple 芯片 Mac（约 23 GB）。Apache-2.0。

<p align="center">
  <img src="docs/assets/v2/bba_zh.png" width="100%" alt="Big Bench Audio：智子 v2 97.1，超越 OpenAI 全系实时语音模型">
</p>
<p align="center">
  <img src="docs/assets/v2/v1v2_zh.png" width="100%" alt="v1 到 v2：Full-Duplex-Bench 84.3 到 98.2，附和时抢话 34.5% 到 0%，工具调用 43% 到 49%，VoiceBench BBH 77.5 到 88.5">
</p>

## 成绩

| | **智子 v2** | OpenAI 最好的语音模型 | 智子 v1 |
|---|---:|---:|---:|
| Big Bench Audio（说出口的回答） | **97.1** | 96.6（GPT-Realtime-2 High） | 81.8 |
| 副语言理解，11 个公开数据集 | **51.5** | 40.9（GPT-audio-1.5） | 50.2 |
| Full-Duplex-Bench v1.0 四类平均 | **98.2** | | 84.3 |
| 你只说「嗯」时误接话（越低越好） | **0%** | | 34.5% |
| 你只是停顿时误接话，真人 / 合成（越低越好） | **3.2% / 0%** | | 35.2% / 22.6% |
| 被打断后停下并回应 | **100%** | | 97.5% |
| 工具调用，Full-Duplex-Bench v3 Pass@1 | **49%** | | 43% |
| VoiceBench BBH / MMSU / OpenBookQA | **88.5 / 82.3 / 93.6** | | 77.5 / 74.4 / 92.1 |
| 你说完到它开口（最快，一张 H100） | **0.25 秒** | | |

<sub>均为自测，一张 H100，思考和声音同卡。Big Bench Audio：题目按实时语速念给模型，由模型自己决定何时开口，说出口的回答转写后由 GPT-4.1 判分，发布配置，1,000 题全量；其他模型的分数取自 Artificial Analysis 语音对语音榜单。副语言：每个模型用相同的提示词和选项轮换。Full-Duplex-Bench：官方脚本和时间窗规则。</sub>

<details><summary>关于 v2 的说明</summary>

- 说结论前有时会先垫一句（「等一下，我确认一下」），等思考跑完。
- 长问题中间有停顿时，它可能提前开口；你接着说，它会把两段合成一轮。
- Mac 版每句话连贯合成，短问题说完到出声约 1.1 秒（M1 Ultra）。

</details>

## 它能做什么

一个模型，整套语音能力。下面这些今天在[创空间](https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2)就能体验。

| | | |
|---|---|---|
| 🧠 [**边说边想**](#边说边想) | 👂 [**听得出你怎么说**](#听得出你怎么说) | 👀 [**看得见**](#看得见) |
| 🎙️ [**零样本克隆任意音色**](#零样本声音克隆) | 🛠️ [**调用你的工具 · Live 模式**](#live-模式兼容-openai-gpt-live) | 🎭 [**任意角色 · 人格 harness · 酒馆**](#任意角色) |
| 🌍 [**14 种语言**](#多语言) | 🔌 [**LiveKit · Pipecat · 酒馆 · OpenClaw**](#生态集成) | 📞 [**打电话给它：+1 650-547-4466**](#随时随地试用) |

### 边说边想

马上开口，同时一条平行的思考流在推理，指引说出口的每一句。思考流可以和声音一起推给你的应用：

<p align="center">
  <img src="docs/assets/v2/think_demo.gif" width="100%" alt="实录：智子一边回答逻辑题，思考流（右侧面板、紫色轨道）一边并行">
</p>

```python
await ws.send(json.dumps({"type": "session.update", "session": {"extra_body": {"thought_events": True}}}))
# 和音频一起收到：{"type": "thought.delta", "delta": "..."} … {"type": "thought.done"}
```

### 听得出你怎么说

声音直接进模型，不经过转文字：语气、情绪、重读哪个词、停顿、笑声、叹气。副语言理解 51.5，SOTA。

<p align="center">
  <img src="docs/assets/v2/paraling_zh.png" width="100%" alt="副语言理解：DuplexJev v2.0（智子 v2）51.5，GPT-audio-1.5 40.9，GPT-Realtime-2.1 35.6">
</p>

### 看得见

给它一张图或打开摄像头，直接聊看到的东西，照样边说边想：

<p align="center">
  <img src="docs/assets/v2/vision_demo_en.png" width="100%" alt="真实对话：智子 v2 看图读出图表内容并用语音回答">
</p>

```python
await ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64_jpeg}))
# 摄像头：在 input_audio_buffer.append 里每秒带一帧 "video_frames": [base64_jpeg]
```

### 零样本声音克隆

给智子几秒钟的录音，它就用这个声音和你实时对话。无需微调，无需重启，一张卡。现在就能在创空间用 v2 试：上传 3–10 秒的音频。自己部署时，智子家族每个版本都支持（v2 自 12-09 更新起）。

https://github.com/user-attachments/assets/74bd6096-b6fc-4433-a1d7-d3e967107193

```bash
pip install -U "sophon-realtime[trt]"
sophon-realtime download --source modelscope
cp alice.wav model/voices/                      # 3–10 秒，单人录音
sophon-realtime serve                           # 然后设置 "voice": "alice"
```

新增、替换、删除声音都在下一次请求生效。克隆的声音照样能被打断、会附和、会笑；用一种语言的录音克隆的声音，也能说另一种语言。录音只留在你自己的服务器上（[详细说明](tag/README_CN.md)）。视频里还演示了 [Live 模式](live/README.md)：查天气、查新闻这类请求交给你自己的后端，智子一边继续聊，拿到结果后再说出来。

**请只克隆自己的声音，或已获得声音主人许可的声音；不得用于冒充他人或欺诈。**

<details>
<summary>英文原版</summary>

https://github.com/user-attachments/assets/7f0627b0-fae4-4633-b412-88cb24942ab8

</details>

### Live 模式（兼容 OpenAI GPT-Live）

**v2 自己决定什么时候调用你的工具**，工具在跑时它不冷场：Full-Duplex-Bench v3 工具调用 Pass@1 **49%**（v1 43%）。工具调用和 Live 模式已经在我们的生产语音助手里跑着。

**是什么。** Live 模式让智子当智能体的「嘴和耳朵」，真正干活的是你自己的系统。[`live/`](live/README_CN.md) 是一个小网关：对外说 OpenAI GPT-Live 协议，后面接 32B 的 Tag 或 Flash 引擎。按 GPT-Live 写的应用，只要换地址和 key 就能切到智子。同一个网关还提供 OpenAI Realtime 接口，给 LiveKit、Pipecat 智能体用。

**怎么工作。**

1. 智子照常听、判断什么时候轮到自己、接话。
2. 遇到要查询或办事的请求（时间、天气、新闻、记忆、设备控制），它先说一句「我帮你查一下」，用 `session.delegation.created` 事件把任务交给**你的**后端。
3. 后端处理期间，它继续陪用户聊，用户照样可以说话、打断。
4. 后端用 `session.commentary.append` 回结果，智子用自己的话说出来；`session.thinking.append` 可以补充背景信息，不会被念出来。

```
你的应用（GPT-Live 客户端）──语音──▶ Live 网关 ──▶ 智子引擎（Tag / Flash）
                           ◀──声音──┘      │
你的后端 ◀── delegation.created ───────────┘
         ──── commentary.append ──▶ 智子把结果说出来
```

也可以设 `SOPHON_LIVE_BACKEND` 指向一个 OpenAI 兼容的模型，由网关自己处理委派：智子负责通话，后台的大模型负责推理和调工具。后台用 DeepSeek V4 Pro 时，Big Bench Audio 从 81.2 升到约 83。

**怎么试。** 先照常启动 32B 引擎，再在旁边启动网关（同一个 Python 环境，不用另外安装）：

```bash
cd sophon-realtime/tag && GPU=0 PORT=8000 bash start.sh                  # 或 flash/
cd ../live && BUILD=tag PORT=8000 LIVE_PORT=8780 bash start_live.sh
```

- **浏览器：** 打开 `http://HOST:8780/`，对着麦克风问天气、问时间，就能看到委派卡片、演示后端的回答和协议事件日志。
- **自动测试：** `python live_test.py --url ws://HOST:8780/v1/live/sessions` 会播放 14 条录好的问题（7 条应该委派、7 条不该委派），用模拟后端回答，打印每条是否委派和首包时间。单张 H100 上两个引擎 7 条查询都委派并答对；直接回答首包约 0.3–0.6 秒，委派时约 0.6–0.8 秒。
- **接自己的客户端：** 连 `ws://HOST:8780/v1/live/sessions`（GPT-Live）或 `ws://HOST:8780/v1/realtime`（OpenAI Realtime，函数调用）。

**v2。** v2 开源包（29B 和 4bit）两者都有。工具调用直接在 v2 网关上用（OpenAI Realtime 函数调用，chat completions 也支持 `tools`）：声明了工具时，模型想好要不要调之前不出声；调用工具时先说一句短话，结果回来后另起一段按结果回答。`bash serve.sh --live` 会在它前面再起这个 Live 网关，端口 P+3（GPT-Live 协议 `/v1/live/sessions`，OpenAI Realtime `/v1/realtime`）。细节见[模型卡](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B)。

v1 家族里，Live 模式要用 32B 版，4B 版暂不支持委派。协议覆盖范围、key、`say` 扩展、框架示例和已知局限见 [live/README_CN.md](live/README_CN.md)。

### 任意角色

四种方式给它一个角色，从一句话到带记忆的完整人格：

- **现成角色，创空间里直接选。** 智子、孙悟空、福尔摩斯、塞拉菲娜，每个角色都有自己的性格和声音。
- **一句话写自己的角色。** 写进 `session.update` 的 `instructions`。边说边想、听语气、看图，角色里照样都在。
- **人格 harness：记得住、能办事的角色。** 我们的托管角色平台，已经在为设备厂商跑语音产品：
  - **角色**：模板里写人设、说话风格、情绪系统；每个用户或设备一个角色。
  - **长期记忆**：跨会话记住人、偏好和以前聊过的事。
  - **真正办事的后台**：天气、新闻、搜索、技能，还有你自己的设备工具（MCP），交给后台办，前台的声音不冷场。
  - **设备接入**：全双工 TCP / WebSocket 协议，支持音频、文字、图片和摄像头画面；连接时带 `engine=v2`，前台就是智子 v2。
  - [文档](https://api.adventists.cn/console/docs/harness) · [可运行的示例](https://github.com/adventists-ai/realtime-device-examples) · [控制台](https://api.adventists.cn/console/)
- **酒馆（SillyTavern）。** [sophon-sillytavern](https://github.com/adventists-ai/sophon-sillytavern) 把你的角色卡变成全双工语音通话：直接听你说话，一秒内接话，随时可以打断。可以接自己的服务器，也可以接我们的 API（送 3 小时），每个角色还能配自己克隆的声音。

想让它完全变成你的？[微调](#微调)。

### 微调

可以用 [ms-swift](https://github.com/modelscope/ms-swift) 以 LoRA 方式调整大脑（人设、语气、领域知识、工具调用）：32B 用一张 80 GB 显卡，4B 用一张 24 GB 显卡（训练约占 12 GB，CPU 上合并）；声音、声音标签和接话能力都会保留。详见 [finetune/](finetune/README_CN.md)。

### 多语言

用你自己的语言和它聊。智子实时语音会用你说的语言回答。

**v2 实测（12-08）：**我们用日语、韩语、德语、法语、西班牙语、俄语、意大利语、葡萄牙语、越南语、泰语、阿拉伯语和粤语各问 v2 一个问题，十二种全部听懂、答对；其中韩语、法语、俄语、意大利语、葡萄牙语、越南语和阿拉伯语全程用提问的语言回答。加上中英文，一共 14 种语言。

分语言：

| 语言 | 状态 |
|---|---|
| 中文、英文 | 完整支持 |
| 意大利语、德语、西班牙语、法语、葡萄牙语 | 可直接对话：发音清晰，基础问答正确率 80%–92%，多轮对话接近英语水平 |
| 日语 | 日常对话可用：Flash 版（32B、4B）和 4B-E2E |
| 俄语 | Flash 版、v2 可用 |
| 韩语 | v2 可直接对话 |
| 越南语、阿拉伯语 | v2 可直接对话 |

<sub>内部测试，2026 年 11 月：15 种语言各 20 道口语问题，另用 Omnilingua-AudioMC 测了 8 种语言的多轮对话（不含葡萄牙语）。2026 年 12 月日语复测：每个版本 90 道口语问题。日语是我们重点投入的语言，后续版本会持续加强。</sub>

### 生态集成

- **[LiveKit Agents 和 Pipecat](docs/frameworks_CN.md)**：把 Sophon-Realtime 作为智能体的实时模型，Realtime 模式（`livekit-plugins-sophon`，或 Pipecat 的 OpenAI Realtime 服务）和 Live 模式（GPT-Live 客户端委派）都可以。实测框架只多约 0.05 秒。
- **[酒馆 SillyTavern](https://github.com/adventists-ai/sophon-sillytavern)**：和角色全双工语音通话。在酒馆 → 扩展 → 安装扩展里安装，连接自己的 Sophon-Realtime 服务器或 API。
- **[OpenClaw Talk](docs/openclaw.md)**：让 Sophon 做 [OpenClaw](https://github.com/openclaw/openclaw) 的实时语音。在 OpenClaw 的网页端或 iOS App 里直接对话；需要查日历、邮件、文件或上网时，Sophon 把问题交给 OpenClaw 的 agent，再把结果说出来。目前支持 v1 32B、Apple 芯片 Mac（32 GB 内存以上），已用真实 Talk 通话端到端测过；v2 和 GPU 版在接入中。指南由社区贡献者 [@brandonulrich](https://github.com/brandonulrich) 编写并实测（英文）。

### 随时随地试用

- **浏览器：**[创空间](https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2)，不用显卡，不用注册（HF 上也有 [Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2)）。
- **电话：**+1 650-547-4466，由 v2 接听。
- **API：**[api.adventists.cn/console](https://api.adventists.cn/console/)，OpenAI Realtime 事件格式，送 3 小时。

<sub>视觉、音色克隆、工具调用和 Live 模式都已在 v2 开源包里（12-09 更新；Live 模式用 `bash serve.sh --live`）。</sub>

## 最新进展

- **2026-12-10 · 第二篇论文上线 arXiv**：《Easy to Reconstruct, Hard to Generate》，讲语音模型该生成什么样的目标。[arXiv:2612.14317](https://arxiv.org/abs/2612.14317)
- **2026-12-09 · 技术报告上线 arXiv**：《Speak Early, Commit Late》，讲清 v2 怎么边说边想。[arXiv:2612.12517](https://arxiv.org/abs/2612.12517)
- **2026-12-08 · Sophon-Realtime v2**：边说边想，语音推理 97.1，一张显卡。[在线体验](https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2)
- **2026-12-01 · 同一场考试，四个开源模型**：4B 在每项测试上都领先 Haru-4B、PersonaPlex-7B、Moshi。[结果](bench/compare_4b/README.md)
- **2026-11-30 · 接入 LiveKit、Pipecat**：当智能体的语音，框架只多约 0.05 秒。[教程](docs/frameworks_CN.md)
- **2026-11-29 · 4B 可以微调**，单卡约 12 GB。[微调指南](finetune/README_CN.md#7-4b-版sophon-realtime-4b-tag---flash---e2e)

<details><summary>更早的进展</summary>

- **2026-11-24 · 浏览器里直接聊**，不用显卡、不用注册。[Hugging Face Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime)
- **2026-11-30 · 打电话体验**（v1）：+1 650-547-4466，拨通就能聊。
- **2026-11-19 · 酒馆（SillyTavern）插件**：和角色实时通话。[sophon-sillytavern](https://github.com/adventists-ai/sophon-sillytavern)
- **2026-11-18 · v1.5**：4B 上 24 GB 显卡（4 位）和 16 GB 的 Mac。[详情](#更小的机器)
- **2026-11-16 · v1.4：Sophon-Realtime 4B 版**，Tag、Flash、E2E 一张消费级显卡就能跑。[详情](#4b-版)
- **2026-11-14 · 在线 API**，兼容 OpenAI Realtime，送 3 小时免费对话。[控制台](https://api.adventists.cn/console/)
- **2026-11-13 · Mac 版**：Apple 芯片上用 MLX 本地运行。[mac/](mac/README_CN.md)
- **2026-11-13 · v1.2**：长回复完整说完；Flash-4bit 一张 32 GB 显卡就能跑。[发布说明](https://github.com/adventists-ai/sophon-realtime/releases/tag/v1.2.0)
- **2026-11-11 · v1.1：零样本声音克隆**，几秒录音即可。[演示](#零样本声音克隆)
- **2026-11-11 · E2E 成为正式版本**，单卡运行，首包约 0.25 秒。[详情](#e2e)
- **2026-11-09 · 在线体验和 Live 模式上线**（兼容 OpenAI GPT-Live）。[Live 模式](#live-模式兼容-openai-gpt-live)
- **2026-11-08 · v1.0**：Tag、Flash、E2E 首次开源发布。

</details>

每个版本（包括修复版）的详细改动：[更新记录](CHANGELOG.md) · [GitHub Releases](https://github.com/adventists-ai/sophon-realtime/releases)

## 工作方式

一个 27B 模型同时负责听、判断你说完没有、思考和说话。说话流可以先开口，但不能抢先下结论：任何判断或数字，都要等思考到位才说出口。我们把这叫做**早开口，晚下结论**。

<details>
<summary><b>点开查看：架构、五条规则、流速控制、同模型对照实验、走过的弯路、微调建议</b></summary>

<br>

### 一个大脑，三个角色

![一个大脑，三个角色](docs/assets/v2/how/arch_zh.png)

- **话轮判断。** 不靠静音检测。模型自己听你的声音，判断你是说完了、还在说、只是附和还是在犹豫；它说话时也在听，分得清你是打断还是只说了一声「嗯」。
- **思考流。** 直接从音频推理，不经过转文字。你一停顿就开始想，不等话轮确认。闲聊想得短，逻辑题想得长。
- **说话流。** 每说一句前，先读一次最新的思考。
- **出声。** 文字逐字流进 Sophon-TTS-Flash（1.7B），一条回复一口气说完。从判定开口到出声约 0.1 秒。

### 一次回答是怎么发生的

![一次回答是怎么发生的](docs/assets/v2/how/timeline_zh.png)

让两条流同时跑不难，难的是让它们配合。直接并排跑，说话流会在思考到达前就下结论：Big Bench Audio 只有 87%，而同一份权重先想完再说是 97.5%。五条规则补上了这个差距：停顿就开始想；从不等着开口；只说已经想到的；想到了才下结论；只按听到的声音判分。

### 流速控制

![流速控制](docs/assets/v2/how/pacing_zh.png)

语言模型写一句十个词的话只要零点几秒，嗓音说出来却要三四秒。所以只有当剩余待播的声音不到 1.2 秒时，才写下一句。写作速度被压到说话的速度，整段回复的时长都成了思考时间：92% 的回复，在写最后一句之前已经看到完整的思考。

### 同一个模型，五种回答方式

![同模型对照实验](docs/assets/v2/how/controlled_zh.png)

同一份权重、同一张 GPU、同一套 1,000 道题，只改回答方式。不思考、直接回答只有 52.7%。边说边想但不管什么时候下结论，11.6% 的回复会改口；v2 只有 2.2%。和「先想完再说」比，准确率的差别在统计上不显著，但用户 1.2 秒就能听到声音，而不是沉默 5.6 秒。

### 我们走过的路

![研发演进](docs/assets/v2/how/road_zh.png)

### 微调建议

![微调建议](docs/assets/v2/how/finetune_zh.png)

自己微调时，每条样本的思考要和答案一致，并且要混入整个系统在推理题上的逐句轨迹作为回放数据。答案和思考矛盾的样本，会教说话流忽略思考。

### 部署方式

大脑跑在普通 vLLM 上，声音跑在 vLLM-Omni 上，一个小网关把两者编排起来，对外是 OpenAI Realtime 风格的 WebSocket。一条命令同时启动三者。

以上图表都来自 Sophon-Realtime v2 技术报告[《Speak Early, Commit Late》](https://arxiv.org/abs/2612.12517)（Big Bench Audio，按说出口的语音判分）。对照实验和标题成绩不是同一次运行。

</details>

## 快速上手

**没有显卡？** 在[魔搭创空间](https://www.modelscope.cn/studios/AdventistsAI/Sophon-Realtime-v2)或 [Hugging Face Space](https://huggingface.co/spaces/adventists-ai/Sophon-Realtime-v2) 直接对话；或者用在线 API：在 [api.adventists.cn/console](https://api.adventists.cn/console/) 注册，连接 `wss://api.adventists.cn/sophon/v1/realtime?model=sophon-realtime-v2`（OpenAI Realtime 事件格式）。

**一张 80 GB 显卡**（Linux、Python 3.12）：

```bash
modelscope download --model AdventistsAI/Sophon-Realtime-v2-29B --local_dir Sophon-Realtime-v2-29B
#   或：hf download adventists-ai/Sophon-Realtime-v2-29B --local-dir Sophon-Realtime-v2-29B
cd Sophon-Realtime-v2-29B
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple   # 国内加这一行
uv venv --python 3.12 venv && source venv/bin/activate
uv pip install vllm==0.30.0 --torch-backend=auto
uv pip install vllm-omni==0.30.0
uv pip install duplexjev-vllm==0.6.0 aiohttp numpy
uv pip install "nvidia-cuda-nvcc==13.2.*"     # CUDA 编译器固定在 13.2（新版会让语音模型的算子编译失败）
bash serve.sh --gpu 0 --port 8000          # 加 --live 启动 Live 模式（端口 8003）
```

看到 `Sophon-Realtime v2 is ready: ws://0.0.0.0:8000/v1/realtime` 就可以连接任何 OpenAI Realtime 风格的客户端，或运行 `python client_example.py question.wav`。启动约 3–5 分钟，会自动预热。加 `--tts-gpu 1` 把语音模型放到第二张卡上，开口更快。

**一张 32 GB 显卡**：步骤相同，换成 `Sophon-Realtime-v2-29B-4bit`。`serve.sh` 识别到 4 位权重会自动用小显存参数（约占 27 GB）。

**Mac**（Apple 芯片，约 23 GB 内存；自带 MLX 引擎）：

```bash
modelscope download --model AdventistsAI/Sophon-Realtime-v2-29B-MLX --local_dir sophon-v2-mlx
cd sophon-v2-mlx
uv venv --python 3.12 venv && source venv/bin/activate
uv pip install mlx==0.32.5 mlx-lm==0.32.2 mlx-audio==0.6.9 mlx-whisper transformers soundfile numpy scipy sounddevice livekit
python live.py --lang zh     # 中文；不加 --lang 是英文；戴耳机加 --no-aec
```

**llama.cpp（GGUF）**，CUDA 或 Metal：给 llama.cpp 打上我们的补丁，`serve.sh` 会启动两个 `llama-server` 和全双工引擎。步骤见 [GGUF 模型卡](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-GGUF)。

## 版本

| 版本 | 硬件 | 开口 | 说明 |
|---|---|---|---|
| [**Sophon-Realtime-v2-29B**](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B) | 一张 80 GB 显卡 | 约 0.5 秒 | 满精度，上面的成绩都是这一版 |
| [**Sophon-Realtime-v2-29B-4bit**](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-4bit) | 一张 32 GB 显卡 | 约 1 秒 | 大脑和声音都是 4 位 |
| [**Sophon-Realtime-v2-29B-MLX**](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-MLX) | Apple 芯片的 Mac，约 23 GB | 约 1 秒 | 自带 MLX 引擎；全双工，可打断，带回声消除 |
| [**Sophon-Realtime-v2-29B-GGUF**](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-v2-29B-GGUF) | 一张显卡（CUDA，约 33 GB）或 Mac（Metal，约 36 GB） | 显卡上约 1.5 秒 | llama.cpp 加我们的补丁；大脑 Q4_K_M 或 Q8_0 |

四个版本在 Hugging Face（adventists-ai）上同名同步。全系列合集：[魔搭合集](https://www.modelscope.cn/collections/AdventistsAI/Sophon-Realtime)。

## 智子家族的其他成员：Tag、Flash、E2E、4B

智子家族的其他版本：会笑会叹气的 **Tag** 声音、一张卡 40 路的 **Flash**、开口最快的 **E2E**，以及 24 GB 显卡或 16 GB Mac 就能跑的 4B 版。

<details>
<summary><b>v1 演示、亮点和成绩图</b></summary>

### v1 演示

和智子实时语音的真实对话录屏，未剪辑、未加速。记得打开声音。

https://github.com/user-attachments/assets/1d9442ef-84b0-45a3-acd4-2d05a9562397

<details>
<summary>英文演示</summary>

https://github.com/user-attachments/assets/4d6c74f5-3bbf-4dc2-8b11-f90ff85de4a2

</details>

### v1 亮点

- **VoiceBench 82.8、Big Bench Audio 81.8%：开源全双工里最强的「大脑」。** 两项都是开源全双工模型第一，VoiceBench 与 GPT-4o-mini-Audio 持平。三个版本共用这个大脑。
- **副语言理解 48.6，综合第一：听得懂语气。** 在 LISTEN、StressTest、MSPB 公开基准上高于 Gemini 3.8 Flash（46.9）和 Qwen3-Omni（44.6）。它直接从声音里听出情绪、重音、反讽、笑声和叹气。它的耳朵是我们开源的语音决策模型 [DuplexJev](https://github.com/adventists-ai/duplexjev/blob/main/README_CN.md)。
- **NVV-SuperBench：Tag 版中文 0.86、英文 0.80，说得出语气。** 什么时候笑、叹气、换气、清嗓子，由模型根据对话自己决定；声音把这些标记演出来，不会把标签念出来。
- **会说你的语言：中文、英文和五种欧洲语言，更多语言陆续加入。** 意大利语、德语、西班牙语、法语、葡萄牙语开箱即用，日语可用 Flash 版和 4B-E2E，俄语可用 Flash 版，韩语是下一个。详见[多语言](#多语言)。
- **Full-Duplex-Bench v1.0 话轮：32B 97.3、4B 各版本 96.3–98.6，开源模型第一，和闭源 GPT-Realtime（96.0）持平。** 你停顿时它等着，该它说时及时接上，你插话它马上停（PersonaPlex 68.7、Haru-4B 64.7、Moshi 49.4）。4B 版一张消费级显卡或一台 Mac 就能跑。
- **快，而且比刚发布时更快：Flash 版首包约 0.22 秒，E2E 版约 0.25 秒。** 你说话的全程它都在听，回复边听边起草；你插话，它马上停下，回答你的新问题。负载高时也快：一张卡 40 路并发，Flash 版首包仍约 0.33 秒。
- **Full-Duplex-Bench v3 工具调用 Pass@1 48%，高于 Grok（43%）；接话成功率 100%：能干活。** 支持 [Live 模式](live/README_CN.md)，可以和后端大模型联合工作；兼容 OpenAI GPT-Live 的接口格式。每句回答都有文字记录，可以审计。
- **三个版本都只要一张 80 GB 显卡、一条命令。** Tag 和 Flash 基于 vLLM-Omni 部署；单卡建议并发 Tag、E2E 16 路，Flash 40 路。原生支持正在并入 vLLM-Omni 官方仓库（[#11149](https://github.com/vllm-project/vllm-omni/pull/11149)，评审中），我们实测速度持平或更快。代码和权重都是 Apache-2.0，可以商用。

<p align="center">
  <img src="docs/assets/bench/scorecard_zh.png" width="100%" alt="Sophon-Realtime 评测一览">
</p>

<details>
<summary>全部评测图</summary>

<p align="center">
  <img src="docs/assets/bench/fdb1_turn_zh.png" width="100%" alt="Full-Duplex-Bench v1.0 话轮，开源模型">
  <img src="docs/assets/bench/voicebench_zh.png" width="100%" alt="VoiceBench 总分，全双工模型">
</p>
<p align="center">
  <img src="docs/assets/bench/bba_zh.png" width="100%" alt="Big Bench Audio">
  <img src="docs/assets/bench/fdb3_zh.png" width="100%" alt="Full-Duplex-Bench v3 工具调用 Pass@1">
</p>
<p align="center">
  <img src="docs/assets/bench/paraling_zh.png" width="100%" alt="副语言理解，公开基准合计">
</p>
<p align="center">
  <img src="docs/assets/bench/nvv3_zh.png" width="100%" alt="NVV-SuperBench，三个版本的非语言声音">
</p>

</details>

<sub>除注明外均为自测。Full-Duplex-Bench v1.0：两组停顿处理、顺畅接话、用户打断四项平均，官方脚本，按官方计分只计测试时间窗内的语音（2026-11-27 起；之前我们的计分把时间窗之后说的词也算进去，分数偏低，例如 32B 94.0、4B-Tag 94.3）；Haru-4B 用其自带服务和默认角色卡自测，其他模型取 FDB 官方表。VoiceBench：官方评测脚本，gpt-4o-mini 裁判；AlpacaEval 用标准 199 题子集。Big Bench Audio：GPT-4.1 对语音回答的转写打分，其他模型数据来自 Artificial Analysis。Full-Duplex-Bench v3：多次运行取最好，其他系统数据来自 FDB v3 论文（2026 年 4 月）。副语言理解：所有模型同样的提示词和选项轮换。NVV-SuperBench：官方题目与指标，每类每种语言 50 条，Gemini 3 Flash 裁判；三个版本念同一批带标签的回复文字，同用 Chelsie 音色。延迟和并发：单张 H100 80 GB，用户在 10 秒内陆续接入。</sub>

</details>

<details>
<summary><b>快速上手和版本：Tag、Flash、E2E、4B</b></summary>

### 快速上手（v1）

**没有显卡？** 直接用在线 API：在 [api.adventists.cn/console](https://api.adventists.cn/console/)（海外用 [api.adventists.ai/console](https://api.adventists.ai/console/)）注册，送 3 小时免费对话（按 Flash 计）。接口兼容 OpenAI Realtime 协议，地址 `wss://api.adventists.cn/sophon/v1/realtime`（HTTP：`https://api.adventists.cn/sophon/v1`），`model` 填 `sophon-realtime-tag`、`sophon-realtime-flash` 或 `sophon-realtime-e2e`。完整的 Python 示例见[接口文档](https://api.adventists.cn/console/docs)。

**最快**（Tag 版，一张 80 GB 显卡）：

```bash
pip install "sophon-realtime[trt]"   # Python 3.12、Linux、CUDA 13；会装好 vLLM-Omni、Tag 插件和 TensorRT
sophon-realtime serve           # 首次运行自动下载 Sophon-Realtime-32B-Tag（约 42 GB），然后在 8000 端口提供服务
```

> **一定要带 `[trt]`。** 没有 TensorRT 时说话段走纯 PyTorch，高并发下慢约 3 倍（16 路：首包约 2.4 秒，而不是约 0.75 秒，还会卡顿 1–1.5 秒）。
> 现在 `sophon-realtime serve` 启动时如果没装 TensorRT 会给出警告。

**4B 版，一张 24 GB 显卡**（Flash-4B，占用约 21 GB）：

```bash
git clone https://github.com/adventists-ai/sophon-realtime && cd sophon-realtime/flash
bash install.sh
modelscope download --model AdventistsAI/Sophon-Realtime-4B-Flash --local_dir ./model
GPU=0 PORT=8000 bash start.sh   # 识别到 4B 模型会自动选它的配置
python client_example.py --wav my_question.wav --lang zh --voice chelsie
```

**Mac**（Apple 芯片，推荐 36 GB 及以上统一内存；用 MLX 本地运行；16 GB 的 Mac 用 4B 版：`SIZE=4B bash mac/install.sh`）：

```bash
cd sophon-realtime && bash mac/install.sh   # 安装环境并下载 Sophon-Realtime-32B-Flash-4bit-MLX（约 24 GB，国内自动走魔搭）
~/sophon-mac/sophon                         # 对着麦克风说话
```

详见 [mac/README_CN.md](mac/README_CN.md)。

<details>
<summary>一键脚本（Tag、Flash；独立虚拟环境）</summary>

**Tag**（一张 80 GB 显卡）：

```bash
git clone https://github.com/adventists-ai/sophon-realtime && cd sophon-realtime/tag
bash install.sh                 # 建环境、装 vLLM-Omni 和插件、下载权重（约 45 GB）
GPU=0 PORT=8000 bash start.sh
python client_example.py --wav my_question.wav --lang zh
```

**Flash**（一张 80 GB 显卡）：

```bash
cd sophon-realtime/flash
bash install.sh
modelscope download --model AdventistsAI/Sophon-Realtime-32B-Flash --local_dir ./model
GPU=0 PORT=8000 bash start.sh
python client_example.py --wav my_question.wav --lang zh --voice chelsie
```

两者都提供 `ws://HOST:PORT/v1/realtime`（全双工，OpenAI Realtime 风格）和 `POST /v1/chat/completions`（语音进，文字 + 语音出）。详见 [tag/README_CN.md](tag/README_CN.md) · [flash/README_CN.md](flash/README_CN.md)。

</details>

### v1 版本

同一个大脑，三种把回复变成声音的方式：**Tag**（声音最有表现力）、**Flash**（最快，单卡最多 40 路）、**E2E**（又快又有表现力，自研引擎）。每种都有 32B 大脑（一张 80 GB 显卡）和 4B 大脑（一张 24–32 GB 显卡，或 16 GB 的 Mac）。拿不准就这样选：大显卡用 Tag，消费级显卡用 Flash-4B。

<details>
<summary>版本对比：Tag、Flash、E2E、4B 和更小的机器</summary>

#### 三个版本，同一个大脑

三个版本的大脑完全相同：同一个 32B 模型负责听你说话、判断你说完没有、写出回复。区别只在于**回复怎么变成声音**。

| | **Tag**（推荐） | **Flash** | **E2E** |
|---|---|---|---|
| 怎么出声 | 大脑写出带声音标签的回复（`[laughter]`、`[sigh]`、`<strong>…</strong>` 等），由一个擅长表演的语音模型演出来 | 同样是带标签的回复，交给更轻、更快的语音模型来说（每 80 ms 一帧，一次前向） | 不经过语音 token：一个小巧的说话头（约 3.5 亿参数）边读带标签的回复，边直接生成连续的声音向量，再由解码器还原成声音 |
| 适合 | 表现力优先：陪伴、角色、演示 | 速度和并发优先：客服、车机、一张卡服务很多人 | 既要表现力、又要最快的首包；自研引擎，方便改动 |
| 非语言声音（NVV-SuperBench，英 / 中） | **0.80 / 0.86** | 0.63 / 0.77 | 0.75 / 0.85 |
| 单路首包 | 约 0.45 s | **0.22 s** | **约 0.25 s** |
| 每张 80 GB 卡建议并发 | 16 路 | **40 路** | 16 路 |
| 零样本音色克隆 | **支持**，3–10 秒参考音（[用法](tag/README_CN.md#零样本音色克隆)） | **支持**，3–10 秒参考音（[用法](flash/README_CN.md#零样本音色克隆)） | **支持**，5–12 秒参考音（[用法](e2e/README_CN.md#零样本音色克隆130-新增)） |
| 显卡 | **1** × 80 GB | **1** × 80 GB | **1** × 80 GB |
| 部署 | vLLM-Omni，一条命令 | vLLM-Omni，一条命令 | 自研引擎或 vLLM-Omni，一条命令 |
| 权重 | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Tag) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-v1) | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-Flash) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-Flash) | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-E2E) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-E2E) |
| 代码 | [`tag/`](tag/README_CN.md) | [`flash/`](flash/README_CN.md) | 自研引擎：[`docs/deploy_CN.md`](docs/deploy_CN.md) · vLLM-Omni：[`e2e/`](e2e/README_CN.md) |

**怎么选？** 想让声音"会演"，先用 **Tag**；最看重单卡能接多少人，用 **Flash**；想要最快的首包、同时保留会笑会叹气的表现力，用 **E2E**。Tag 和 Flash 接口相同，之后可以随时切换；E2E 用自研引擎，1.1.4 起也可以用 vLLM-Omni 部署（接口与 Tag、Flash 相同）。

##### 4B 版

同样三个版本，换上 4B 大脑（[DuplexJev-4B-Para](https://www.modelscope.cn/models/AdventistsAI/DuplexJev-4B-Para) 加写标签的适配器），一张消费级显卡就能跑。发声部分和音色与 32B 版相同；不收图片。

| | **Tag-4B** | **Flash-4B** | **E2E-4B** |
|---|---|---|---|
| 显卡 | 一张 32 GB（占用约 27 GB） | 一张 24 GB（占用约 21 GB） | 一张 32 GB（占用约 31 GB） |
| Full-Duplex-Bench v1.0（4 项平均；32B：97.3） | 98.2 | 96.3 | 98.6 |
| 单路首包（RTX PRO 6000） | 0.40 秒 | 0.21 秒 | 0.31 秒 |
| 安装 | `SIZE=4B bash install.sh` | `bash install.sh` + [权重](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Flash) | `SIZE=4B bash install.sh` |
| 权重 | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Tag) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Tag) | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Flash) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash) | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-E2E) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E) |

4B 大脑保留了对话能力（接话、附和、被打断就停、声音标签比例和标准答案一样），但知识和推理弱很多：VoiceBench 62.4（32B：82.8），Big Bench Audio 44.3%（32B：81.8%）。适合本地演示、陪伴和角色对话、话轮研究；需要回答准确时用 32B 版或[在线 API](https://api.adventists.cn/console/)。**4B 版目前不支持工具调用**（该调工具时它不会调用，见 [#20](https://github.com/adventists-ai/sophon-realtime/issues/20)）；要用工具或 Live 模式的委派，请用 32B 版。`start.sh` 识别到 4B 模型会自动选它的配置。

###### 更小的机器

| | **Tag-4B-W4** | **Mac 4B 版**（Flash-4B 的 MLX 版） |
|---|---|---|
| 硬件 | 一张 24 GB 显卡（4090 / 3090 一档，占用约 21 GB） | 16 GB 及以上内存的 Apple 芯片 Mac（占用约 11 GB） |
| 改了什么 | 大脑的语言模型用 4 位（GPTQ W4A16）；语音、声音标签和速度与 Tag-4B 相同 | 大脑的语言模型用 8 位；你说完 0.3–0.5 秒开口（M4 Max） |
| 安装 | 在 `tag/` 里 `SIZE=4B-W4 bash install.sh` | `SIZE=4B bash mac/install.sh` |
| 权重 | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Tag-W4) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Tag-W4) | [魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-4B-Flash-MLX) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX) |

两者都是把显存 / 内存限制在目标机器的大小下测得的（H100 按 24 GB 预算；M4 Max 把 MLX 限制在 16 GB Mac 给 GPU 的量），还没在真实的 24 GB 显卡和 16 GB Mac 上测过，欢迎反馈。与全精度版的对比见模型卡。

#### E2E

E2E 版中间不经过语音 token。一个小巧的说话头（约 3.5 亿参数）在大脑还在写回复的时候就开始读，边读边生成连续的声音向量（每秒约 6.5 帧），再由 2 步解码器和声码器还原成 24 kHz 音频。笑、咳嗽、叹气、呼吸和重读都由说话头自己在同一条流里发出来。整套系统跑在**一张 80 GB 显卡**上，使用我们的自研引擎：[docs/deploy_CN.md](docs/deploy_CN.md)。权重：[魔搭](https://www.modelscope.cn/models/AdventistsAI/Sophon-Realtime-32B-E2E) · [HF](https://huggingface.co/adventists-ai/Sophon-Realtime-32B-E2E)。

单张 H100 上全新安装后的实测：单路首包约 0.25 秒；16 路用户在 10 秒内陆续到达时，首包中位数 0.44 秒、P90 0.56 秒，没有回复出现播放落后。NVV-SuperBench：英文 0.75 / 中文 0.85。完整表格见 [docs/deploy_CN.md](docs/deploy_CN.md)。这一版用一个内置音色说中文和英文；需要音色克隆或更多语言，请用 Tag 或 Flash。

E2E 版有两种部署方式，权重相同、声音相同：自研引擎（[docs/deploy_CN.md](docs/deploy_CN.md)，上面的数字），或者像 Tag、Flash 一样作为一个 vLLM-Omni 模型（[e2e/](e2e/README_CN.md)：提供 `/v1/realtime` 和 `/v1/chat/completions`；单路首包约 0.3 秒，16 路首包中位数 0.35 秒）。以上都是在 H100 上测的。E2E 的发声部分在 RTX PRO 6000 上慢约一倍（单卡约 4–8 路）；在这类显卡上需要更高并发时请用 Tag 或 Flash。

</details>

### v1 工作方式

- **一直在听。** 每次你停顿，同一个模型用一个 token 判断：你说完了、还在说、只是附和，还是在想。
- **提前起草，按时开口。** 你第一次停顿时它就开始起草，判定轮到自己时立刻说出来；如果你接着说，草稿在你听到之前就丢掉。
- **不只写说什么，还写怎么说。** 大脑会标出哪里该笑、叹气、换气、咳嗽、加重语气；Tag 和 Flash 把这些标记演出来，不会念出来。
- **可以随时打断。** 你一插话它就停下，对话历史里只保留你真正听到的那部分。

</details>

## 同一团队的其他项目

- **[DuplexJev](https://github.com/adventists-ai/duplexjev/blob/main/README_CN.md)**：语音大模型一次前向，回答语音智能体需要的所有判断（说完没、打断、情绪、重音），只要 92 毫秒。

## 引用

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

上文的副语言结果包含 [StressTest](https://github.com/slp-rl/StressTest)（句子重音），它也是我们听觉模型 DuplexJev 的训练数据之一。如果引用这些结果，也请引用：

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

## 许可

代码和权重均为 [Apache-2.0](LICENSE)。第三方组件见各版本目录下的 `NOTICE`。

<p align="center"><sub>智子系列 · <a href="https://github.com/adventists-ai">AI 降临派 Adventists AI</a></sub></p>

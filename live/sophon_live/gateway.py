"""GPT-Live compatible server (wss://<host>/v1/live/sessions) in front of a Sophon-Realtime engine.

Client protocol (same as OpenAI GPT-Live with client delegation):
  in : session.start, session.input_audio.append, session.input_image.append (Sophon extension: one JPEG, base64), session.commentary.append, session.thinking.append, session.instructions.append, session.close
  out: session.started, session.output_audio.delta (continuous ~100 ms frames, silence when idle), session.output_transcript.delta,
       session.input_transcript.delta, session.delegation.created, session.commentary.appended, session.closed, error
Delegation: the model gets one tool, `delegate`. When it calls it, the gateway emits session.delegation.created; commentary (to be
said, in the model's own words) and thinking (background only) appended for that delegation go back to the model as the tool
result and it answers aloud."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import time
import uuid
from collections import deque

import numpy as np
import websockets
from websockets.http11 import Response
from websockets.datastructures import Headers

from .adapters import V2Adapter, VllmOmniAdapter, make_adapter, make_engine
from .echo_gate import EchoGate
from . import denoise
from . import sched
from .realtime import RealtimeSession

log = logging.getLogger("sophon_live")

FRAME_MS = 100
# 下行提前量（2026-11-13，优必选"开头超慢速播放"）：默认 0 = 严格按实时一帧一帧发（GPT-Live 语义）。
# >0 时有语音可发就最多提前这么多毫秒发出去，让设备端播放缓冲先攒起来；代价是被打断时设备上最多多播这么长。
DOWNLINK_LEAD_S = float(os.environ.get("SOPHON_LIVE_LEAD_MS", "400")) / 1000   # 12-01 灰度转正：默认 400
# 设备端播放（session.start playback:"client"，Claude 11-30）：生成多少发多少，最多领先这么多毫秒
CLIENT_LEAD_MS = int(os.environ.get("SOPHON_LIVE_CLIENT_LEAD_MS", "30000"))
TRANSCRIPT_LEAD_MS = 200            # GPT-Live's output transcript runs ~200 ms ahead of the audio
DELEG_QUIET_S = float(os.environ.get("SOPHON_LIVE_DELEG_QUIET", "0.6"))   # commentary chunks arriving this close together are merged
DEFAULT_VOICE = os.environ.get("SOPHON_LIVE_VOICE", "chelsie")
API_KEYS = {k.strip() for k in os.environ.get("SOPHON_LIVE_API_KEYS", "").split(",") if k.strip()}
FRAME_KEY = os.environ.get("SOPHON_LIVE_FRAME_KEY", "")          # camera side channel (/v1/live/frames); empty = disabled
# 设备图片（2026-11-14）：session.input_image.append 进来的图，在 IMG_FRESH_S 秒内每 IMG_RESEND_S 秒随音频重发一次
# （引擎只用 3 秒内的帧）；过期后关掉"能看见"的提示，免得模型对着旧画面说话。
IMG_FRESH_S = float(os.environ.get("SOPHON_LIVE_IMG_FRESH_S", "10"))
IMG_RESEND_S = float(os.environ.get("SOPHON_LIVE_IMG_RESEND_S", "1.5"))
IMG_MAX_B64 = 600_000
FRAME_WINDOW = float(os.environ.get("SOPHON_LIVE_FRAME_WINDOW", "4"))
SESSIONS: dict = {}                                               # live session id -> LiveSession (for the camera side channel)
VISION_RULE = {"zh": "\n\n用户现在打开了摄像头，你能直接看到画面：和画面有关的问题（看看这是什么、我穿的什么等）直接根据画面回答，不要委派，也不要说你看不见。",
               "en": "\n\nThe user's camera is on and you can see it directly: answer anything about what is in view (what is this, what am I wearing) "
                     "from the picture yourself; do not delegate it and never say you cannot see."}
CJK = re.compile(r"[㐀-鿿]")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍～~*#`_>]+")


# SOPHON_LIVE_SAY_GUARD=1（客户网关试点，Claude 11-13）：模型嘴上说"我帮你查一下 / 我帮你打开…"，
# 这一轮却没有调用 delegate，就由网关替它补一次委派（task = 用户最近的话）。实测老角色偶发整场只说不做：
# 第一次漏调之后同一会话会照着学，这层兜底把它拦在第一次。
SAY_GUARD = os.environ.get("SOPHON_LIVE_SAY_GUARD", "1") == "1"   # 12-01 灰度转正：默认开
SAY_GUARD_RE = re.compile(r"(我帮你|帮你|我来|让我|我去|我马上|马上帮你|这就帮你|我给你)(查|搜|找|看看|看一下|问|打开|关|开|调|跳|放|播|设置|定|叫)|我查查|我查一下|(给你|为你|帮你|我)(来|做|唱|跳|拍|飞|摆)(个|一个|一首|一段|一下|首|段|《)|^(来啦|好嘞|这就来|马上来)[。！!，,]?$|I'?ll (check|look|turn|switch|play)|let me (check|look|turn|switch|play)"
                           r"|(確認|調べ|チェック|見て|探し|検索)(します|しますね|してみます|てみます|てみますね|ますね|てきます)|少々お待ち|お調べ"
                           r"|(つけ|消し|開け|閉め|流し|かけ|再生し|設定し|上げ|下げ)(ます|ますね|てみます)", re.I)
# 数字守卫（Claude 11-14）：本轮没委派，回复里却出现天气类实时数字（气温/湿度/风速…）→ 截住不播，按用户原话补委派
NUM_GUARD = SAY_GUARD and os.environ.get("SOPHON_LIVE_NUM_GUARD", "1") == "1"
NUM_GUARD_RE = re.compile(r"(天気|天气|気温|气温|温度|湿度|風速|风速|最高|最低|晴|雨|雪|曇|阴|weather|temperature|humidity)[^。！？!?\n]{0,20}?[0-9０-９一二三四五六七八九十]+(\.[0-9]+)?\s*(度|℃|°|％|%|m/s|メートル|米)"
                          r"|(?<![何今一])([0-9０-９]+(\.[0-9]+)?|[二三四五六七八九十][十]?[一二三四五六七八九]?)\s*(度|℃|°C)(?![目と数])", re.I)


PROGRESS_RE = re.compile(r"^.{0,38}…$", re.S)        # thinker 的进度提示：短、以"…"结尾
# 评测 V1：talker 在回复里写表情标签（[表情:开心]、【惊恐】）或自己唱歌，当成没委派，补一次委派
TAG_GUARD = os.environ.get("SOPHON_LIVE_TAG_GUARD") == "1"
TAG_RE = re.compile(r"[\[【](表情|动作)?[:：]?[\u4e00-\u9fff/]{1,6}[\]】]")
REFUSE_GUARD = os.environ.get("SOPHON_LIVE_REFUSE_GUARD") == "1"   # 评测 V5：talker 自称"没法做表情/动作"时补委派，让后端按设备真实能力决定
REFUSE_RE = re.compile(r"(无法|没法|没办法|不能|做不了|做不出|不会)[^。！？]{0,10}(表情|动作|跳舞|唱|飞吻|拍照|调音量)")
REFUSE_EARLY = os.environ.get("SOPHON_LIVE_REFUSE_EARLY") == "1"   # 评测 W_E：拒绝话一出现就截掉不播，并按用户原话委派
DEV_REQ_RE = re.compile(r"表情|动作|唱|跳|飞.?吻|拍照|拍张|音量|点头|摇头|眨眼")
SING_REQ_RE = re.compile(r"唱|跳舞|跳个|跳一")
# 完成守卫（Claude 11-30，设备客户）：用户要设备做事（开关灯、关机、抽签、摇一摇…），模型这一轮没委派，
# 嘴上却说"灯已经打开了 / 这就关机 / 帮你抽个签"，按用户原话补委派，让后端真去调设备工具。
DONE_GUARD = os.environ.get("SOPHON_LIVE_DONE_GUARD", "1") == "1"
DONE_RE = re.compile(r"(已经?|都)(帮你|给你|为你)?(打开|开好|开了|开启|关掉|关好|关了|关闭|关上|调好|调到|调大|调小|设好|设置好|放好|播放|切换)"
                     r"|这就(给你|帮你)?(关机|关|开|打开|调|放|播|抽|摇|算)|马上(关机|关|开)|正在(关机|关|开|打开|调|抽)"
                     r"|(灯|机|音量)[^。！？!?，,]{0,4}(已|好了|开了|关了)|(帮你|给你|为你|我来)(抽|摇|算|测|预测|占卜|粉碎|清理|消除)")
DEV_ACT_RE = re.compile(r"(开|关|调|打开|关掉|关闭)[^。！？!?]{0,6}(灯|机|音量|声音|空调|电视|窗帘)|(灯|音量|声音)[^。！？!?]{0,4}(开|关|大|小|调)"
                        r"|关机|开机|重启|抽签|抽个签|预测|算一卦|算命|占卜|摇一摇|粉碎|坏情绪|拍照|拍张|音量")
CAPABILITY_RE = re.compile(r"(可以|能|会)[^。！？!?]{0,24}(帮你|给你|为你)|需要我帮你|要不要我|I can (help|check|look)", re.I)   # "我可以帮你查天气" 是介绍能力，不是要去做
VOICEBANK_RE = re.compile(r"v_[a-z0-9_.-]{1,62}")   # 音色库里的角色音色名（与引擎 voices 目录命名规则一致）


def clean_text(t: str, lang: str) -> str:
    """Transcript as spoken: no emoji / markdown symbols, no line breaks."""
    t = EMOJI.sub("", t).replace("\r", "")
    t = re.sub(r"\s*\n\s*", "" if lang == "zh" else " ", t)
    return re.sub(r" {2,}", " ", t)

DELEGATE = {
    "zh": {"type": "function", "name": "delegate",
           "description": "把需要后端完成的事交给后端助手：查实时或外部信息（时间、日期、天气、新闻、搜索）、查用户的记忆和资料、控制设备或调用任何功能、"
                          "看图。调用前先用一句很短、贴合这件事的口语回应用户：查信息才说“我查一下”；唱歌、做动作或表情、开关设备就说“好嘞”“来啦”“这就开”这类，不要每次都说“我帮你查一下”。闲聊、常识和你自己就知道的知识直接回答，不要调用。",
           "parameters": {"type": "object", "properties": {"task": {"type": "string", "description": "一句话写清楚用户要什么"}}, "required": ["task"]}},
    "en": {"type": "function", "name": "delegate",
           "description": "Hand work that needs the backend to the backend assistant: live or external information (time, date, weather, news, search), "
                          "the user's memories and profile, controlling devices or calling any function, looking at images. Before calling, say one very short spoken phrase that you're on it. Answer chit-chat, general "
                          "knowledge and anything you already know yourself without calling it.",
           "parameters": {"type": "object", "properties": {"task": {"type": "string", "description": "What the user wants, in one sentence"}}, "required": ["task"]}},
}
SPOKEN_RULE = {"zh": "\n\n你的回复会被直接合成为语音说出来：用自然的口语，一般一两句；只写要说出口的话，不要写括号说明、表情或格式符号。",
               "en": "\n\nYour reply is spoken aloud: use natural spoken language, usually one or two sentences; write only the words to be "
                     "spoken, no parenthetical notes, emoji or markdown."}
# 创空间（2026-11-08）：按语言追加的底层规则（SOPHON_LIVE_EXTRA_FILE = {"zh": ..., "en": ...}），没设就不加
try:
    EXTRA = json.load(open(os.environ["SOPHON_LIVE_EXTRA_FILE"], encoding="utf-8")) if os.environ.get("SOPHON_LIVE_EXTRA_FILE") else {}
except Exception:  # noqa: BLE001
    EXTRA = {}
EN_MARK = ("Please respond in English", "respond in English")
RESULT_EXTRA = {"zh": os.environ.get("SOPHON_LIVE_RESULT_EXTRA_ZH", ""), "en": os.environ.get("SOPHON_LIVE_RESULT_EXTRA_EN", "")}
RESULT_FMT = {"zh": ("后端结果（只能根据这段内容回答，用你自己的口语自然地告诉用户，不要提到后端或工具；内容里没有的信息绝对不要自己编。"
                     "如果它说没查到、想不起来或请用户再说一遍，就照这个意思告诉用户）：\n{c}",
                     "背景信息（不要照读，只在需要时用自己的话简短回应；不要编造其中没有的事实）：\n{c}"),
              "en": ("Backend result (answer only from this text, in your own natural spoken words; don't mention the backend or tools; never "
                     "invent anything that is not in it. If it says nothing was found or asks the user to repeat, tell the user exactly that):\n{c}",
                     "Background information (don't read it out; use it only if needed, in your own words; don't invent facts not in it):\n{c}")}
PROGRESS_FMT = {"zh": "后端还在处理（这是进度，不是结果）。用一句很短的口语让用户稍等，不要重复你刚说过的话，不要编结果：\n{c}",
                "en": "The backend is still working (progress, not the result). Say one very short phrase asking the user to hold on; don't repeat "
                      "what you just said and don't invent a result:\n{c}"}
# (unified v2 engine) progress updates go as final=false and do not close the call, so v2 needs no special delegation mode any more
DELEG_MODE = os.environ.get("SOPHON_LIVE_DELEG_MODE", "model")   # model: every backend update goes to the model, which decides to speak or <wait>; rules: gateway heuristics
DELEG_DEBOUNCE_S = float(os.environ.get("SOPHON_LIVE_DELEG_DEBOUNCE_S", "3"))     # the same delegate text sent again within this many seconds -> dropped
DELEG_MAX_PER_MIN = int(os.environ.get("SOPHON_LIVE_DELEG_MAX_PER_MIN", "8"))    # per-session delegation cap per minute (circuit breaker)
IDLE_UPDATE_S = float(os.environ.get("SOPHON_LIVE_IDLE_UPDATE", "7.0"))   # model mode: no backend news by then -> tell the model once, it may say a short "hold on"
UPDATE_FMT = {
    "zh": ("【后端更新｜委派开始后 {t:.0f} 秒｜距你上次开口 {gap} 】\n{body}\n你最近说过：「{last}」\n\n"
           "怎么回应：\n- 如果上面有用户要的新结果（答案、查到的内容、已经办好、或者没查到）：用你自己的口语自然地告诉用户，只依据上面的内容，"
           "绝对不要编造，不要提后端或工具。\n- 如果只是进度、后台背景，或者结果你已经告诉过用户了（只说过“我帮你查”不算告诉过）：你上次开口不到 6 秒的话，只输出 <wait>，"
           "不要说任何话；已经等了比较久的话，可以说一句很短、自然、和之前不重复的话让用户稍等。"),
    "en": ("[Backend update | {t:.0f} s since the delegation | {gap} since you last spoke]\n{body}\nYou last said: \"{last}\"\n\n"
           "How to respond:\n- If there is a new result the user wants (an answer, what was found, done, or nothing found): tell the user in your "
           "own natural spoken words, based only on the text above; never invent anything; don't mention the backend or tools.\n- If it is only "
           "progress, background, or a result you have already told the user (having said that you would check does not count): if you spoke less than 6 s ago, output only <wait> and say nothing; if the "
           "user has been waiting a while, you may say one very short, natural line (not a repeat) asking them to hold on."),
}
UPDATE_PARTS = {"zh": ("要转达给用户的内容：", "后端的进度 / 思考（不用照读）：", "（还没有新内容）"),
                "en": ("Content to pass on to the user: ", "Backend progress / thinking (don't read it out): ", "(nothing new yet)")}
RESULT_MIN_CHARS = int(os.environ.get("SOPHON_LIVE_RESULT_MIN_CHARS", "15"))    # shorter commentary = a progress line
PROGRESS_AFTER_S = float(os.environ.get("SOPHON_LIVE_PROGRESS_AFTER", "5.0"))  # speak held progress once if no result by then
RESULT_MERGE_S = float(os.environ.get("SOPHON_LIVE_RESULT_MERGE", "1.6"))     # multi-stage backends: merge result pieces arriving this close together
SHORT_WAIT_S = float(os.environ.get("SOPHON_LIVE_SHORT_WAIT", "1.8"))          # how long a short commentary waits to see if the backend keeps working
INPUT_CONTENT_TYPES = {"developer": {"input_text"}, "user": {"input_text"}, "assistant": {"output_text", "text"}}


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    try:
        from scipy.signal import resample_poly
        g = np.gcd(sr_in, sr_out)
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except Exception:  # noqa: BLE001
        n = int(round(x.size * sr_out / sr_in))
        return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


def split_pieces(text: str) -> list[str]:
    """1-2 character pieces, punctuation on its own (GPT-Live transcript granularity)."""
    out, i = [], 0
    while i < len(text):
        if text[i] in "。，,、！!？?;；.":
            out.append(text[i]); i += 1; continue
        if CJK.match(text[i]):
            out.append(text[i:i + 2]); i += 2; continue
        j = i
        while j < len(text) and not CJK.match(text[j]) and text[j] not in "。，,、！!？?;；":
            j += 1
            if text[j - 1] == " " and j - i > 1:
                break
        out.append(text[i:j]); i = j
    return [p for p in out if p]


# 扩展事件 session.output_audio.done（一段回复的声音放完），只给打开开关的网关（半双工 8888-8890）
AUDIO_DONE_EVENT = os.environ.get("SOPHON_LIVE_AUDIO_DONE") == "1"

class ASR:
    """Input transcript (GPT-Live sends session.input_transcript.delta; duplex clients build the delegated task from it)."""

    def __init__(self, path: str, device: str = "cuda"):
        import torch
        import transformers
        self.torch = torch
        self.proc = transformers.AutoProcessor.from_pretrained(path)
        self.model = transformers.AutoModelForMultimodalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device

    def __call__(self, a16k: np.ndarray) -> str:
        with self.torch.inference_mode():
            inp = self.proc.apply_transcription_request(audio=a16k).to(self.device, self.torch.bfloat16)
            o = self.model.generate(**inp, max_new_tokens=200)
            return self.proc.decode(o[:, inp["input_ids"].shape[1]:], return_format="transcription_only")[0].strip()


BARGE_MS = int(os.environ.get("SOPHON_LIVE_BARGE_MS", "200"))          # user voiced this long while Sophon is talking -> stop playback
BARGE_MIN_RMS = float(os.environ.get("SOPHON_LIVE_BARGE_RMS", "0.015"))
# 引擎 merge & abort 后，新回复沿用同一个 response_id；网关 VAD 打断过的回复，等用户安静这么久后放行后续音频（Claude 11-13 undrop）
UNDROP_QUIET_MS = int(os.environ.get("SOPHON_LIVE_UNDROP_QUIET_MS", "300"))
# 11-30 回声识别：拿下发音频当参考，上行里判成她自己回声的帧衰减后再给停播判断 / ASR / 引擎（Claude，见 echo_gate.py）
ECHO_GATE = os.environ.get("SOPHON_LIVE_ECHO_GATE", "0") == "1"

# session.response.cancel in full duplex: it stops the current reply only, like the user talking over it. Delegations go on and later replies are heard.
# 0 = the half-duplex path for both (the gate stays closed until the next commit; full duplex has none, so nothing is heard any more).
DUPLEX_CANCEL = os.environ.get("SOPHON_LIVE_DUPLEX_CANCEL", "1") == "1"

class LiveSession:
    def __init__(self, ws, args, asr, asr_lock):
        self.ws, self.args, self.asr, self.asr_lock = ws, args, asr, asr_lock
        self.id = "sess_" + uuid.uuid4().hex[:24]
        self.rate = 16000
        self.lang = "zh"
        self.instructions = ""
        self.started = False
        self.closed = False
        self.closing = False
        self.cancel_gate = False
        self.engine: VllmOmniAdapter | V2Adapter | None = None
        self.timeline_ms = 0
        self.play: deque = deque()                     # (np.int16 samples at client rate, rid)
        self.play_buf = np.zeros(0, np.int16)
        self.resp: dict = {}                           # rid -> {"text": str, "released": int, "audio_s": float, "played_s": float, "start_ms": int|None, "done": bool, "asr_wait": bool}
        self.cur_rid: str | None = None
        self.client_play = False                       # 设备端播放：不控速，按虚拟播放时钟记账
        self.lead_s = DOWNLINK_LEAD_S
        self.audio_done_ev = AUDIO_DONE_EVENT
        self.vplay_end = 0.0                           # 已下发的有声音频按实时播放，预计播完的时刻（monotonic）
        self.vplay_q: deque = deque()                  # (预计开始播放时刻, frame, voiced, rid)
        self.user_audio: list = []                     # f32 16 kHz chunks since the last cut
        self.user_t0: int | None = None
        self.asr_task: asyncio.Task | None = None
        self.deleg: dict = {}                          # delegation id -> {"call_id", "chunks": [(kind, text)], "timer"}
        self.last_client_audio = 0.0
        self.tasks: list = []
        self._delegating: dict = {}                    # task -> call_id while waiting for ASR or a guard
        self.bi_rem = np.zeros(0, np.float32)          # barge-in VAD: 20 ms frame remainder
        self.bi_noise = 0.003; self.bi_voiced = 0; self.bi_gap = 0; self.voiced_t = 0.0
        self.echo = EchoGate() if ECHO_GATE else None; self.echo_log_t = 0.0
        self.model = "gpt-live-1"
        self.last_text = ""
        self.last_voice_t = 0.0                        # when the assistant's voice was last heard (model-mode updates)
        self.last_said = ""                            # the assistant's latest utterance
        self.start_wall = 0.0; self.claimed = False     # camera side channel
        self.frame = None; self.video = False
        self.img = None; self.img_t = 0.0; self.img_sent = 0.0     # device image (session.input_image.append)

    # ------------------------------------------------------------- out
    async def send(self, ev: dict) -> None:
        ev.setdefault("event_id", "ev_" + uuid.uuid4().hex[:12])
        try:
            await self.ws.send(json.dumps(ev, ensure_ascii=False))
        except websockets.ConnectionClosed:
            self.closed = True

    async def error(self, code: str, message: str, **kw) -> None:
        await self.send({"type": "error", "error": {"code": code, "message": message, **kw}})

    # ------------------------------------------------------------- session start
    @staticmethod
    def _engine_voice(voice: str) -> str:
        """音色名 → 引擎音色。v_ 开头的是音色库里的角色音色（Claude 11-13），原样交给引擎，引擎按 voices/<名>.pt 加载，
        没有这个文件时引擎自己回落默认音色。其余仍走 SOPHON_LIVE_VOICE_<名> 映射 / 默认音色。"""
        v = (voice or "").strip()
        if os.environ.get(f"SOPHON_LIVE_VOICE_{v.upper()}"):
            return os.environ[f"SOPHON_LIVE_VOICE_{v.upper()}"]
        if VOICEBANK_RE.fullmatch(v):
            return v
        return DEFAULT_VOICE

    async def on_start(self, ev: dict) -> bool:
        cap = int(os.environ.get("SOPHON_LIVE_MAX_SESSIONS", "0") or 0)   # 客户 E2E 通道限路数（Claude 11-13）
        if cap and len(SESSIONS) >= cap:
            await self.error("server_error", f"capacity_exceeded: this engine serves at most {cap} concurrent sessions"); return False
        sess = ev.get("session") or {}
        fmt = (sess.get("audio") or {}).get("format") or {}
        rate = int(fmt.get("rate") or 16000)
        if fmt.get("type", "audio/pcm") != "audio/pcm" or rate not in (16000, 24000):
            await self.error("invalid_value", f"Invalid value: audio.format {fmt}. Supported: audio/pcm at 16000 or 24000 Hz."); return False
        items = sess.get("input") or []
        hist = []
        for it in items:
            role = (it or {}).get("role", "")
            allowed = INPUT_CONTENT_TYPES.get(role)
            if allowed is None:
                await self.error("invalid_value", f"Invalid value: {role!r}. Unsupported role."); return False
            texts = []
            for part in (it or {}).get("content") or []:
                if (part or {}).get("type") not in allowed:
                    await self.error("invalid_value", f"Invalid value: {(part or {}).get('type')!r}."); return False
                texts.append(str(part.get("text", "")))
            if role in ("user", "assistant"):
                hist.append({"role": role, "text": "".join(texts)})
            else:                                            # developer messages join the instructions
                sess["instructions"] = (sess.get("instructions") or "") + "\n" + "".join(texts)
        # SOPHON_LIVE_HISTORY_MODE=summary（客户网关用，Claude 11-13）：上一场会话的历史不当成真实轮次喂引擎，
        # 而是折成一段参考文字放进 instructions。实测历史轮次里只有"我帮你打开灯"这种文字、没有委派记录，
        # 引擎会照着学，之后只说不委派（history=0 时委派正常）。
        if hist and os.environ.get("SOPHON_LIVE_HISTORY_MODE", "drop") == "drop":
            hist = []
        if hist and os.environ.get("SOPHON_LIVE_HISTORY_MODE") == "summary":
            lines = "\n".join(("用户：" if h["role"] == "user" else "你：") + h["text"] for h in hist[-12:] if h["text"].strip())
            sess["instructions"] = (sess.get("instructions") or "") + (
                "\n\n<上次聊天记录>\n（仅供了解上下文。里面没有记录你当时调用过哪些能力，这次遇到需要查询或操作的事，"
                "仍然要按委派策略处理，不要只口头答应。）\n" + lines + "\n</上次聊天记录>")
            hist = []
        self.rate = rate
        self.model = sess.get("model") or "gpt-live-1"
        self.instructions = sess.get("instructions") or ""
        probe = self.instructions + "".join(h["text"] for h in hist)
        self.lang = "zh" if (not probe or len(CJK.findall(probe)) >= max(4, 0.05 * len(probe))) else "en"
        if any(m in self.instructions for m in EN_MARK):   # 客户的中文人设 + 英文语言指令 → 英文会话
            self.lang = "en"
        if os.environ.get("SOPHON_LIVE_LANG"):
            self.lang = os.environ["SOPHON_LIVE_LANG"]
        # 日语会话（Claude 11-13 ja）：内部模板仍用 zh/en，只把说话语言单独交给引擎（Flash 的 TTS 按它选语言），补充规则改成默认说日语
        self.speak_lang = "ja" if "日本語で回答" in self.instructions else self.lang   # 只认客户人设里的日语语言指令；按假名数量判断会被聊天回顾里的日语带偏（11-14）
        self.turn_mode = "client" if (sess.get("turn_detection") or {}).get("type") in ("client", "manual") else ""   # 半双工（Sophon 扩展）
        _pb = sess.get("playback") or ((sess.get("audio") or {}).get("output") or {}).get("playback") or ""
        if _pb == "client":                         # 设备端播放（Sophon 扩展）
            self.client_play = True; self.audio_done_ev = True
            try: self.lead_s = max(0.1, float(sess.get("output_lead_ms") or CLIENT_LEAD_MS) / 1000)
            except (TypeError, ValueError): self.lead_s = CLIENT_LEAD_MS / 1000
            log.info("session %s playback=client lead=%.1fs", self.id, self.lead_s)
        voice = (sess.get("audio") or {}).get("output", {}).get("voice") or "marin"
        self.ns = denoise.make(sess, self.id)          # 按会话开的上行降噪（audio.input.noise_reduction），见 denoise.py
        delegation = sess.get("delegation") or {}
        tools = [DELEGATE[self.lang]] if delegation.get("type") == "client" else []
        if tools and getattr(self, "speak_lang", self.lang) == "ja":   # Claude 11-14：日语会话的过渡语用日语
            t0_ = dict(tools[0]); t0_["description"] = t0_["description"].replace("调用前先用一句很短的口语告诉用户你去处理一下",
                                                                               "调用前先用一句很短的日语口语（比如「確認しますね」「ちょっと調べますね」）告诉用户你去处理一下，不要说中文")
            tools = [t0_]
        self.eng_i = pick_engine(self.args)
        eng_url, eng_bridge = engine_pairs(self.args)[self.eng_i]
        if sched.enabled():                                   # 12-03 统一调度：向调度服务 sophon_sched 领位置（连不上就用原引擎）
            self.lease = sched.Lease(self.id)
            try:
                eng_url, eng_bridge = await self.lease.acquire(eng_url, eng_bridge)
            except sched.Busy as e:
                self.eng_i = None
                log.warning("session %s refused by sched: %s", self.id, e)
                await self.error("server_busy", "all engines are busy, please retry in a minute"); return False
        ENG_LOAD[self.eng_i] = ENG_LOAD.get(self.eng_i, 0) + 1
        log.info("session %s -> engine %s (load %s)", self.id, eng_url, dict(ENG_LOAD))
        self.engine = make_engine(self.args) if self.args.engine == "mlx" else make_adapter(eng_url, eng_bridge)
        try:
            await self.engine.start(instructions=self._sys(), voice=self._engine_voice(voice),
                                    lang=self.lang, tools=tools, history=hist, tts_lang=getattr(self, "speak_lang", self.lang),
                                    turn_mode=self.turn_mode)
        except Exception as e:  # noqa: BLE001
            log.exception("engine start failed")
            await self.error("server_error", f"engine unavailable: {e}"); return False
        self.started = True; self.start_wall = time.time(); SESSIONS[self.id] = self
        await self.send({"type": "session.started", "session": {
            "id": self.id, "object": "live.session", "model": self.model, "status": "active", "expires_at": int(time.time()) + 7200,
            "audio": sess.get("audio") or {"format": {"type": "audio/pcm", "rate": rate}}, "delegation": delegation, "store": bool(sess.get("store", False)),
            **({"noise_reduction": "on"} if self.ns is not None else {})}})
        log.info("session %s started lang=%s/" + getattr(self, "speak_lang", "") + " rate=%d instructions=%d chars history=%d delegation=%s", self.id, self.lang, rate,
                 len(self.instructions), len(hist), delegation.get("type"))
        if os.environ.get("SOPHON_LIVE_DUMP_START"):   # 调试：落盘 session.start 实际内容（Claude 11-13）
            try:
                os.makedirs("/tmp/gwstart", exist_ok=True)
                json.dump({"session": sess, "sys": self._sys(), "voice": voice, "lang": self.lang, "hist": hist},
                          open(f"/tmp/gwstart/{self.id}.json", "w"), ensure_ascii=False)
            except Exception:  # noqa: BLE001
                log.exception("dump start failed")
        self.tasks = [asyncio.create_task(self._pump()), asyncio.create_task(self._engine_events()), asyncio.create_task(self._idle_feed())]
        return True

    def _sys(self) -> str:
        extra = EXTRA.get(self.lang, "")
        if getattr(self, "speak_lang", "") == "ja":
            extra = extra.replace("默认说中文", "默认说日语")
            extra += "需要交给后端处理时，先说的那句过渡语也用日语（比如「確認しますね」「ちょっと調べますね」），不要说中文的“我帮你查一下”。"
        ctx = "".join(f"\n\n{v}" for v in (getattr(self, "ctx_blocks", None) or {}).values())
        return (self.instructions or "") + ctx + extra + SPOKEN_RULE[self.lang] + (VISION_RULE[self.lang] if self.video else "")

    async def on_frame(self, b64: str) -> None:
        self.frame = b64
        if not self.video:
            self.video = True
            log.info("session %s camera on", self.id)
            await self.engine.set_instructions(self._sys())

    # ------------------------------------------------------------- client events
    async def on_event(self, ev: dict) -> None:
        t = ev.get("type", "")
        if not self.started:
            if t == "session.start":
                if not await self.on_start(ev):
                    await self.close("start_failed")
            else:
                await self.error("invalid_request_error", "first event must be session.start")
            return
        if t == "session.input_audio.append":
            pcm = np.frombuffer(base64.b64decode(ev.get("audio") or ""), "<i2").astype(np.float32) / 32768.0
            a = resample(pcm, self.rate, 16000)
            self.last_client_audio = time.monotonic()
            raw = a
            if self.echo is not None:
                a, k = self.echo.mic(a, self.last_client_audio)
                if k and self.last_client_audio - self.echo_log_t > 5:
                    self.echo_log_t = self.last_client_audio
                    log.info("session %s echo gate: %s", self.id, self.echo.summary())
            if getattr(self, "ns", None) is not None:   # 降噪放在回声门之后；录音（raw）保持原声
                a = self.ns.feed(a)
                if not a.size:                           # 不足 10 ms：留到下一包
                    self._rec(audio=raw); return
            self._user(a, raw)
            if not getattr(self, "turn_mode", ""):   # 半双工下打断由客户端决定（session.response.cancel），网关不按音量停播
                self._barge_check(a)
            fr, self.frame = self.frame, None
            if self.img is not None:
                now = time.monotonic()
                if now - self.img_t > IMG_FRESH_S:                # the last device image is too old: stop claiming we can see
                    self.img = None
                    if self.video:
                        self.video = False
                        log.info("session %s device image stale -> camera off", self.id)
                        await self.engine.set_instructions(self._sys())
                elif fr is None and now - self.img_sent >= IMG_RESEND_S:
                    fr = self.img
                if fr is not None and fr is self.img:
                    self.img_sent = now
            await self.engine.send_audio(a, fr)
        elif t == "session.input_image.append":
            img = ev.get("image")
            if not isinstance(img, str) or not 100 < len(img) < IMG_MAX_B64:
                await self.error("invalid_request_error", "session.input_image.append needs image: base64 JPEG under 450 KB", ev.get("event_id"))
                return
            self.img = img; self.img_t = time.monotonic(); self.img_sent = 0.0
            log.info("session %s device image %d KB", self.id, len(img) * 3 // 4096)
            await self.on_frame(img)
        elif t in ("session.commentary.append", "session.thinking.append"):
            did = ev.get("delegation_id"); content = str(ev.get("content") or "")
            kind = "commentary" if t == "session.commentary.append" else "thinking"
            if kind == "commentary":
                await self.send({"type": "session.commentary.appended", "start_ms": self.timeline_ms, "end_ms": self.timeline_ms, "client_event_id": ev.get("event_id")})
            d = self.deleg.get(did) if did else None
            if d is None:
                log.warning("%s with unknown delegation_id=%s is accepted but has no effect", t, did); return
            if self.closed or d.get("cancelled"):
                return
            if kind == "commentary" and ev.get("speak") is False:
                # 后台分诊判定这次委派不是新请求（回声 / 附和 / 重复）：结案但不开口（2026-11-30 任务台账）
                self._cancel_deleg(d)
                if d.get("call_id"):
                    await self.engine.tool_result(d["call_id"], content or "这件事不用处理，也不用再说。", speak=False)
                log.info("session %s delegation %s closed silently: %s", self.id, did, content[:60])
                return
            d["chunks"].append((kind, content))
            self._schedule_deleg(did, "timer", DELEG_QUIET_S, self._flush_deleg)
        elif t == "session.instructions.append":
            await self.send({"type": "session.commentary.appended", "start_ms": self.timeline_ms, "end_ms": self.timeline_ms, "client_event_id": ev.get("event_id")})
            self.instructions = (self.instructions + "\n" + str(ev.get("content") or "")).strip()
            await self.engine.set_instructions(self._sys())
        elif t == "session.input_audio.commit":     # 半双工扩展：客户端判定这一轮说完了
            log.info("session %s client commit", self.id)
            self.cancel_gate = False
            await self.engine.commit()
        elif t == "session.input_audio.clear":      # 半双工扩展：这一段是噪声，丢掉
            await self.engine.clear_input()
        elif t == "session.response.cancel" and DUPLEX_CANCEL and not getattr(self, "turn_mode", ""):
            self._drop_playback("client cancel (duplex)")
            # While a delegation is open the engine is not cancelled: the v2 engine would drop the turn that waits for the result, and nobody would say it.
            now = time.monotonic()
            waiting = [did for did, d in self.deleg.items() if not d.get("cancelled") and not d.get("posted_final") and now - d.get("t0", 0) < 120]
            if waiting:
                log.info("session %s client cancel: engine not cancelled, delegation %s still open", self.id, waiting[0])
            else:
                await self.engine.cancel()
        elif t == "session.response.cancel":        # 半双工扩展：客户端打断（manual 新一轮 / vad detecting）
            self._drop_playback("client cancel")
            # 引擎不认 cancel，还会把被打断的回复按"附和"接着说（BC resume）。半双工下引擎只该在 commit 之后开口，
            # 所以从打断到下一次 commit 之间引擎吐出的音频 / 字幕一律丢掉（11-28）
            self.cancel_gate = True
            calls = self._cancel_delegations()  # before cancel() yields to a queued update
            await self.engine.cancel()
            # 被打断那一轮还没回来的委派：静默结案（speak=False），之后的进度 / 结果 / 空等提示都不再交给引擎，
            # 否则引擎会在下一次开口时（比如 SPEAK）接着说"我帮你查一下……"（11-28）
            for call_id, did in calls.items():
                await self._interrupt_call(call_id, did)
        elif t == "session.say":                    # 设备 SPEAK（11-28 移植自 live_v3）：用会话音色原样念
            text = str(ev.get("text") or "").strip()[:2000]; eid = ev.get("event_id")
            say = getattr(self.engine, "say", None)
            ok = bool(text) and say is not None and await say(text)
            if ok:
                self.cancel_gate = False                # 打断之后的 SPEAK 也要放出来
                log.info("session %s say queued (%d chars)", self.id, len(text))
                # 12-02 设备客户：委派等待中已经念了调用前提示（"请摇一摇设备"），7 s 的空进度更新会让前台再垫一句——
                # 常常把提示又说一遍，或只冒出一个"啊"。这些委派不再发空进度。
                for _d in self.deleg.values():
                    if not _d.get("posted_any"):
                        _d["cue_said"] = True
                        _tm = _d.get("idle_timer")
                        if _tm is not None:
                            _tm.cancel()
                await self.send({"type": "session.say.queued", "client_event_id": eid})
            else:
                await self.send({"type": "error", "error": {"code": "unsupported", "message": "say not accepted by the engine", "event_id": eid}})
        elif t == "session.note":                   # 12-02 奥莱 demo：给模型一条不出声的提示，挂在最新一轮历史后面（引擎桥接口，像 speak=false 的工具结果）
            # 实测（Tag，换人后问“你认识我吗”）：改 instructions 压不住对话历史（12 次里 8 次照叫旧称呼），挂进历史后 2/12
            text = str(ev.get("text") or "").strip()[:600]; eid = ev.get("event_id")
            tr = getattr(self.engine, "tool_result", None)
            ok = bool(text) and tr is not None and await tr(None, text, speak=False)
            if ok:
                log.info("session %s note added (%d chars)", self.id, len(text))
                await self.send({"type": "session.note.added", "client_event_id": eid})
            else:
                await self.send({"type": "error", "error": {"code": "not_ready", "message": "note not accepted (no turn yet)", "event_id": eid}})
        elif t == "session.context.set":            # 半双工扩展：按名字替换一段补充资料（如技能书检索结果），不越加越长
            key = str(ev.get("key") or "ctx")[:40]; content = str(ev.get("content") or "")[:4000]
            blocks = getattr(self, "ctx_blocks", None)
            if blocks is None:
                blocks = self.ctx_blocks = {}
            if content: blocks[key] = content
            else: blocks.pop(key, None)
            await self.engine.set_instructions(self._sys())
        elif t == "session.update":
            await self.error("unknown_parameter", "Unknown parameter: session.update is not supported after session.start.")
        elif t == "session.close":
            await self.close("close_requested")
        else:
            await self.error("invalid_request_error", f"Unknown event type: {t!r}")

    async def _interrupt_call(self, call_id, did=None) -> None:
        if call_id and not self.closed:
            await self.engine.tool_result(call_id, "用户打断了这一轮，这件事不用再说了。", speak=False)
            log.info("session %s delegation %s cancelled by client", self.id, did or call_id)

    def _start_deleg(self, coro, call_id=None) -> None:
        task = asyncio.create_task(coro)
        self._delegating[task] = call_id
        task.add_done_callback(lambda t: self._delegating.pop(t, None))

    def _schedule_deleg(self, did, key, delay, callback) -> None:
        d = self.deleg[did]
        if d.get(key) is not None:
            d[key].cancel()

        def fire():
            if self.closed or d.get("cancelled"):
                return
            # Cancelling the timer no longer stops the update once this callback has run.
            task = asyncio.create_task(callback(did))
            tasks = d.setdefault("tasks", set())
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        d[key] = asyncio.get_running_loop().call_later(delay, fire)

    def _cancel_deleg(self, d) -> None:
        d["cancelled"] = True
        for key in ("timer", "idle_timer", "progress_timer", "short_timer", "merge_timer"):
            if d.get(key) is not None:
                d[key].cancel()
                d[key] = None
        for task in d.get("tasks", ()):
            task.cancel()

    def _cancel_delegations(self) -> dict:
        """Stop pending work and return the calls that need a silent result on client interruption."""
        calls = {}
        for task, call_id in self._delegating.items():
            if task.cancel() and call_id:
                calls[call_id] = None  # a tool call waiting for ASR may not have a delegation id yet
        self._delegating.clear()
        for did, d in self.deleg.items():
            if not d.get("cancelled"):
                self._cancel_deleg(d)
                if d.get("call_id"):
                    calls[d["call_id"]] = did
        return calls

    async def _flush_deleg(self, did: str) -> None:
        if DELEG_MODE == "model":
            return await self._flush_model(did)
        return await self._flush_rules(did)

    async def _flush_model(self, did: str) -> None:
        """Model mode: every backend update (merged over DELEG_QUIET_S) goes to the model with timing and what it said last;
        the model answers, says a short natural "hold on", or outputs <wait> (silent)."""
        d = self.deleg.get(did)
        if d is None or not d["chunks"]:
            return
        chunks, d["chunks"] = d["chunks"], []
        sent = d.setdefault("sent", set())
        chunks = [(k, c) for k, c in chunks if c.strip() and c.strip() not in sent]
        sent.update(c.strip() for _, c in chunks)
        # Claude 11-17：只有进度提示（"准备用户要求做表情…"）时不交给模型。Flash 收到这种 tool_result 会再说一句
        # "我帮你查一下"并再次调用 delegate，形成每 4–5 秒一次的委派循环（优必选"做个开心的表情"）。长时间没结果由 idle_update 兜底。
        if chunks and all(k == "thinking" and PROGRESS_RE.match(c.strip()) for k, c in chunks):
            log.info("delegation %s: progress line not posted to model: %s", did, chunks[0][1][:40])
            return
        if not chunks:
            return
        await self._post_update(did, chunks)

    async def _post_update(self, did: str, chunks: list) -> None:
        d = self.deleg[did]
        if d.get("cancelled"):
            return
        if d.get("idle_timer") is not None:
            d["idle_timer"].cancel(); d["idle_timer"] = None
        pc, pt, pn = UPDATE_PARTS[self.lang]
        com = "".join(c for k, c in chunks if k == "commentary").strip()
        thk = "\n".join(c for k, c in chunks if k == "thinking").strip()
        body = "\n".join(x for x in ((pc + com) if com else "", (pt + thk) if thk else "") if x) or pn
        gap = time.monotonic() - self.last_voice_t if self.last_voice_t else None
        gap_s = ("还没开过口" if self.lang == "zh" else "never") if gap is None else (f"{gap:.0f} 秒" if self.lang == "zh" else f"{gap:.0f} s")
        out = UPDATE_FMT[self.lang].format(t=time.monotonic() - d["t0"], gap=gap_s, body=body, last=(self.last_said or "")[-80:])
        ho = parse_handoff(com)
        if ho and RESULT_STYLE != "F0":
            out = format_handoff(ho, RESULT_STYLE, d.get("talker_said") or (self.last_said or "")[-80:])
            log.info("delegation %s handoff style=%s say=%r done=%r failed=%r correct=%r", did, RESULT_STYLE, ho.get("说"), ho.get("已做"), ho.get("没做成"), ho.get("纠正"))
        d["posted_any"] = True
        final = bool(ho)
        if com and (len(com) >= 20 or re.search(r"[0-9０-９]|[〇零一二两三四五六七八九十百千万]+[点度分号月年元块岁个°%]", com)):
            d["has_result"] = True                              # 后端真结果已经交给模型（数字守卫据此放行转述，Claude 11-14）
            final = True
        if RESULT_EXTRA.get(self.lang):
            out += "\n\n" + RESULT_EXTRA[self.lang]
        # 12-09 rc7：final 只对 v2 有意义（进度更新不关这次调用，v2 等真结果再开口；v1 引擎照旧每条都说）
        ok = await self.engine.tool_result(d["call_id"], out, speak=True, final=final, say=(ho.get("说") if ho and RESULT_STYLE == "F1" else None))
        self.result_t = time.monotonic(); d["posted_final"] = d.get("posted_final") or bool(final)   # a result that comes after a client cancel is still said
        log.info("delegation %s -> update posted ok=%s (%d commentary chars, %d thinking chars)", did, ok, len(com), len(thk))

    async def _idle_update(self, did: str) -> None:
        d = self.deleg.get(did)
        if d is None or d.get("posted_any") or d.get("cue_said"):
            return
        await self._post_update(did, [])

    async def _flush_rules(self, did: str) -> None:
        """Waiting-phase logic (rules mode). Backends stream a delegation in stages, e.g. a short progress line ("我查一下"), then background
        thinking ("准备查一下…") while a tool runs, then the real result. Only the real result triggers a spoken follow-up:
          - thinking never triggers speech by itself; it marks the backend as "still working" and joins the result as context;
          - a short commentary (< RESULT_MIN_CHARS) is held for SHORT_WAIT_S: if thinking follows, it was a progress line
            (dropped, our own lead-in already covered it); if nothing follows, it was a short result and is spoken;
          - commentary that is long, or that comes after thinking, is the result;
          - if nothing real has arrived PROGRESS_AFTER_S after the delegation, one short "still working" line is spoken."""
        d = self.deleg.get(did)
        if d is None or not d["chunks"]:
            return
        chunks, d["chunks"] = d["chunks"], []
        sent = d.setdefault("sent", set())                       # backends often repeat the same line: use it once
        chunks = [(k, c) for k, c in chunks if c.strip() and c.strip() not in sent]
        sent.update(c.strip() for _, c in chunks)
        if not chunks:
            return
        held = d.setdefault("held", [])
        was_working = d.get("working", False)
        if any(k == "thinking" for k, _ in chunks):
            d["working"] = True
            if d.get("progress_timer") is None and not d.get("progress_spoken"):
                wait = max(0.0, d["t0"] + PROGRESS_AFTER_S - time.monotonic())
                self._schedule_deleg(did, "progress_timer", wait, self._progress)
        com = "".join(c for k, c in chunks if k == "commentary").strip()
        if com and (len(com) >= RESULT_MIN_CHARS or was_working):
            if not d.get("working"):
                await self._result(did, chunks)
            else:                                                # multi-stage backend: it may still add to / correct this
                d.setdefault("res", []).extend(chunks)           # ("让我重新查一下…" then the real answer) -> merge into one reply
                self._schedule_deleg(did, "merge_timer", RESULT_MERGE_S, self._merged)
        elif com:                                                # short and the backend hasn't shown it is still working
            held.extend(chunks)
            self._schedule_deleg(did, "short_timer", SHORT_WAIT_S, self._short_done)
            log.info("delegation %s: short commentary held (%d chars)", did, len(com))
        else:
            held.extend(chunks)
            log.info("delegation %s: thinking held, backend still working (%d chars)", did, sum(len(c) for _, c in chunks))

    async def _merged(self, did: str) -> None:
        d = self.deleg.get(did)
        if d is None:
            return
        d["merge_timer"] = None
        res, d["res"] = d.get("res", []), []
        if res:
            await self._result(did, res)

    async def _short_done(self, did: str) -> None:
        d = self.deleg.get(did)
        if d is None:
            return
        d["short_timer"] = None
        if not d.get("working") and any(k == "commentary" for k, _ in d.get("held", [])):
            await self._result(did, [])                         # nothing followed: it was the (short) result

    async def _result(self, did: str, chunks: list) -> None:
        d = self.deleg[did]
        d["has_result"] = True
        for key in ("progress_timer", "short_timer"):
            if d.get(key) is not None:
                d[key].cancel(); d[key] = None
        held = d.get("held", [])
        # held thinking joins as context; a held short commentary is a progress line if the backend kept working, else part of the result
        keep = [x for x in held if x[0] == "thinking" or not d.get("working")]
        d["held"] = []
        await self._post(did, keep + chunks, progress=False)

    async def _progress(self, did: str) -> None:
        d = self.deleg.get(did)
        if d is None or d.get("progress_spoken") or not d.get("held") or d.get("res"):
            return                                               # a result is already on its way: no progress line
        d["progress_timer"] = None; d["progress_spoken"] = True
        await self._post(did, d["held"], progress=True)
        d["held"] = [x for x in d["held"] if x[0] == "thinking"]

    async def _post(self, did: str, chunks: list, progress: bool) -> None:
        d = self.deleg[did]
        if d.get("cancelled"):
            return
        com = "".join(c for k, c in chunks if k == "commentary").strip()
        thk = "\n".join(c for k, c in chunks if k == "thinking").strip()
        fmt_c, fmt_t = RESULT_FMT[self.lang]
        if progress:
            out = PROGRESS_FMT[self.lang].format(c="\n".join(x for x in (com, thk) if x))
        else:
            out = "\n\n".join(x for x in (fmt_c.format(c=com) if com else "", fmt_t.format(c=thk) if thk else "") if x)
            if RESULT_EXTRA.get(self.lang):
                out += "\n\n" + RESULT_EXTRA[self.lang]
        ok = await self.engine.tool_result(d["call_id"], out, speak=True, final=not progress)
        self.result_t = time.monotonic(); d["posted_final"] = d.get("posted_final") or not progress
        log.info("delegation %s -> %s posted ok=%s (%d commentary chars, %d thinking chars)", did, "progress" if progress else "result", ok, len(com), len(thk))

    # ------------------------------------------------------------- input transcript
    def _rec(self, ev: dict | None = None, audio: np.ndarray | None = None) -> None:
        if not REC_DIR or getattr(self, "_rec_off", False):
            return
        try:
            if getattr(self, "_rec_f", None) is None:
                d = os.path.join(REC_DIR, time.strftime("%Y%m%d", time.gmtime())); os.makedirs(d, exist_ok=True)
                base = os.path.join(d, time.strftime("%H%M%S", time.gmtime()) + "_" + self.id)
                self._rec_f = open(base + ".pcm", "ab"); self._rec_e = open(base + ".jsonl", "a", encoding="utf-8"); self._rec_n = 0
                self._rec_e.write(json.dumps({"type": "start", "t_ms": 0, "wall": time.time(), "lang": self.lang, "instructions": self._sys()[:20000]}, ensure_ascii=False) + "\n")
            if audio is not None:
                self._rec_f.write(np.clip(audio * 32768, -32768, 32767).astype(np.int16).tobytes()); self._rec_n += audio.size
            if ev is not None:
                self._rec_e.write(json.dumps(dict(ev, t_ms=int(self._rec_n / 16)), ensure_ascii=False) + "\n"); self._rec_e.flush()
        except Exception as exc:  # noqa: BLE001
            log.warning("session %s recording disabled: %r", self.id, exc); self._rec_off = True

    def _user(self, a: np.ndarray, raw: np.ndarray | None = None) -> None:
        self._rec(audio=raw if raw is not None else a)
        if self.user_t0 is None:
            self.user_t0 = self.timeline_ms
        self.user_audio.append(a)
        tot = sum(x.size for x in self.user_audio)
        while tot > 16000 * 30 and len(self.user_audio) > 1:      # keep at most the last 30 s
            tot -= self.user_audio.pop(0).size

    def _playing(self) -> bool:
        return bool(self.play) or self.play_buf.size > 0 or (self.client_play and self.vplay_end > time.monotonic())

    def _barge_check(self, a) -> None:
        """User talks over Sophon -> stop playback now. The engine only cuts its history on barge-in
        (the testbench client stops its own player); GPT-Live clients expect the server to go silent."""
        x = np.concatenate([self.bi_rem, a]) if self.bi_rem.size else a
        n = x.size // 320; self.bi_rem = x[n * 320:].copy()
        for i in range(n):
            f = x[i * 320:(i + 1) * 320]; r = float(np.sqrt(np.mean(f * f)))
            thr = max(BARGE_MIN_RMS, self.bi_noise * 3.5)
            if r > thr:
                self.bi_voiced += 20; self.bi_gap = 0
            else:
                self.bi_noise = 0.95 * self.bi_noise + 0.05 * r if r < self.bi_noise * 3 else self.bi_noise
                self.bi_gap += 20
                if self.bi_gap >= 120: self.bi_voiced = 0
            if self.bi_voiced >= BARGE_MS:
                self.voiced_t = time.monotonic()          # the user last spoke for BARGE_MS (see _may_resume)
            if self.bi_voiced >= BARGE_MS and self._playing():
                self.bi_voiced = 0
                self._drop_playback("barge-in (gateway VAD)")

    def _drop_playback(self, why: str) -> None:
        was_playing = self._playing()
        self.play.clear(); self.play_buf = np.zeros(0, np.int16)
        if self.client_play:                           # 设备缓冲里还有没播的：丢掉记账，并通知客户端停播（Claude 11-30）
            self.vplay_q.clear(); self.vplay_end = time.monotonic()
            if was_playing:
                asyncio.ensure_future(self.send({"type": "session.output_audio.cleared", "response_id": str(getattr(self, "_play_rid", "") or ""),
                                                 "reason": "barge_in" if why.startswith("barge-in") else "cancel"}))
        for r in self.resp.values():
            r["text"] = r["text"][: r["released"]]; r["done"] = True; r["dropped"] = True
            if why.startswith("barge-in (gateway VAD)"):
                r["vad_drop"] = True; r["drop_t"] = time.monotonic()
            elif why.startswith("client cancel (duplex)"):
                r["client_drop"] = True; r["drop_t"] = time.monotonic()
        log.info("session %s %s: playback dropped", self.id, why)

    def _may_resume(self, r: dict) -> bool:
        """Can a dropped reply be heard again? The engine may go on under the same response id.
        - dropped by the gateway's VAD (the user talked over it): once the user is quiet (the merged answer keeps the id);
        - dropped by a client cancel in full duplex: once the user has spoken since and is quiet, or once a delegation's result went to the
          engine since (its answer keeps the id). Whatever comes before that is the rest of the interrupted reply."""
        quiet = self.bi_gap >= UNDROP_QUIET_MS
        if r.get("vad_drop"):
            return quiet and time.monotonic() - r.get("drop_t", 0) > 0.3
        if r.get("client_drop"):
            return (quiet and self.voiced_t > r.get("drop_t", 0)) or getattr(self, "result_t", 0.0) > r.get("drop_t", 0)
        return False

    def _cut_user(self) -> asyncio.Task | None:
        """Close the user's segment (a reply or a delegation just started) and transcribe it."""
        if self.asr_task is not None and not self.asr_task.done():
            return self.asr_task
        if not self.user_audio:
            return None
        a = np.concatenate(self.user_audio); t0 = self.user_t0 or self.timeline_ms
        self.user_audio, self.user_t0 = [], None
        fr = a[: a.size // 320 * 320].reshape(-1, 320)
        voiced = np.flatnonzero(np.sqrt((fr ** 2).mean(1)) > 0.01) if fr.size else np.zeros(0, int)
        if voiced.size < 12 or self.asr is None:                  # < 0.24 s of speech: nothing to transcribe
            return None
        a = a[max(0, voiced[0] * 320 - 3200): min(a.size, (voiced[-1] + 1) * 320 + 3200)]
        start = t0 + int(voiced[0] * 20); end = t0 + int((voiced[-1] + 1) * 20)
        self.asr_task = asyncio.create_task(self._asr(a, start, end))
        return self.asr_task

    async def _asr(self, a, start, end) -> None:
        try:
            async with self.asr_lock:
                text = await asyncio.to_thread(self.asr, a)
        except Exception:  # noqa: BLE001
            log.exception("asr failed"); return
        pieces = split_pieces(text)
        if not pieces:
            return
        step = max(1, (end - start) // len(pieces))
        for i, p in enumerate(pieces):
            await self.send({"type": "session.input_transcript.delta", "delta": p, "start_ms": start + i * step, "end_ms": start + (i + 1) * step})
        log.info("session %s user: %s", self.id, text)
        self._rec({"type": "user", "text": text, "start_ms": start, "end_ms": end})
        if not hasattr(self, "user_said"):
            self.user_said = []
        self.user_said = (self.user_said + [(time.monotonic(), text)])[-6:]

    # ------------------------------------------------------------- engine events
    async def _engine_events(self) -> None:
        q = self.engine.q
        while not self.closed:
            e = await q.get(); t = e["t"]
            if t in ("audio", "text"):
                if self.cancel_gate:
                    continue
                rid = e.get("rid") or self.cur_rid or ("r_" + uuid.uuid4().hex[:10])
                if rid in getattr(self, "hard_dropped", ()):              # 数字守卫截掉的回复：引擎还在往下说，整条都不播（Claude 11-14）
                    continue
                if rid != self.cur_rid or rid not in self.resp:
                    self.cur_rid = rid
                    task = self._cut_user()
                    prev = self.last_text.rstrip()
                    lead = ("。" if self.lang == "zh" else ". ") if prev and prev[-1] not in "。！？.!?，,～…" else ""
                    self.resp[rid] = {"text": lead, "released": 0, "audio_s": 0.0, "played_s": 0.0, "start_ms": None, "done": False, "asr": task}
                r = self.resp[rid]
                if r.get("dropped"):
                    if not self._may_resume(r):
                        continue
                    r.update(dropped=False, vad_drop=False, client_drop=False, done=bool(r.get("edone")))
                    log.info("session %s reply %s resumes after a drop (user quiet)", self.id, rid)
                if t == "audio":
                    x = resample(e["pcm"], e["sr"], self.rate)
                    r["audio_s"] += x.size / self.rate
                    self.play.append((np.clip(x * 32768, -32768, 32767).astype(np.int16), rid))
                else:
                    d = clean_text(e["delta"], self.lang); r["text"] += d
                    if d.strip(): self.last_text = d
                    if NUM_GUARD and not r.get("called") and not r.get("guarded") and NUM_GUARD_RE.search(r["text"]):
                        self._num_guard(rid, r)
                    elif REFUSE_EARLY and not r.get("called") and not r.get("guarded") and REFUSE_RE.search(r["text"]):
                        r["guarded"] = True
                        self._drop_playback("refuse-guard")
                        if not hasattr(self, "hard_dropped"): self.hard_dropped = set()
                        self.hard_dropped.add(rid)
                        log.warning("session %s refuse-guard: reply %r refuses a device action -> drop + delegate", self.id, r["text"][-40:])
                        self._start_deleg(self._num_guard_deleg(time.monotonic()))
            elif t == "done":
                rid = e.get("rid") or self.cur_rid
                if rid in self.resp:
                    self._rec({"type": "reply", "rid": rid, "text": (self.resp[rid].get("text") or "")[:2000], "dropped": bool(self.resp[rid].get("dropped"))})
                    self.resp[rid]["done"] = True; self.resp[rid]["edone"] = True
                    self.resp[rid]["prev_done_t"] = getattr(self, "last_done_t", 0.0)
                    self.last_done_t = time.monotonic()
                    if SAY_GUARD and not self.cancel_gate:
                        self._start_deleg(self._say_guard(self.resp[rid]))
                if rid == self.cur_rid:
                    self.cur_rid = None
            elif t == "cancel":
                rid = e.get("rid")
                if rid is None:
                    self._drop_playback("barge-in (engine)")
                elif rid in self.resp and not self.resp[rid].get("dropped"):   # only that reply: a newer one may already be queued
                    r = self.resp[rid]; r["text"] = r["text"][: r["released"]]; r["done"] = True; r["dropped"] = True
                    self.play = type(self.play)(x for x in self.play if x[1] != rid)
                    if not self.play: self.play_buf = np.zeros(0, np.int16)
                    log.info("session %s reply %s cancelled by the engine: its playback dropped", self.id, rid)
            elif t == "tool_call":
                if self.cancel_gate:  # the interrupted turn's tool call can arrive while engine.cancel() is in flight
                    self._start_deleg(self._interrupt_call(e.get("call_id")))
                    continue
                if self.cur_rid in self.resp:
                    self.resp[self.cur_rid]["called"] = True
                if e.get("name") != "delegate":
                    # Claude 11-19：talker 有时直接按 instructions 里列的设备工具 / 后端能力名调用（mcp.adapter.action_execution、get_weather…），
                    # 以前直接忽略，用户只听到一句垫词就没下文（线上各网关累计 31 次）。改成按委派处理：task = 工具名 + 参数 + 用户原话。
                    args_ = e.get("arguments") or {}
                    if isinstance(args_, str):
                        try: args_ = json.loads(args_)
                        except ValueError: args_ = {"raw": args_}
                    said_ = [x for _, x in getattr(self, "user_said", [])][-1:]
                    task_ = (("".join(said_) + "（" if said_ else "") + f"{e.get('name')} {json.dumps(args_, ensure_ascii=False)}" + ("）" if said_ else "")).strip()
                    log.warning("session %s talker called unknown tool %s -> delegating %r", self.id, e.get("name"), task_)
                    e = dict(e, name="delegate", arguments={"task": task_})
                self._start_deleg(self._delegate(e), e.get("call_id"))  # never block the audio path while the transcript finishes
            elif t == "error":
                log.warning("session %s engine: %s", self.id, e.get("message"))
                if "closed" in (e.get("message") or ""):
                    await self.error("server_error", "engine connection lost"); await self.close("server_error"); return

    async def _say_guard(self, r: dict) -> None:
        await asyncio.sleep(1.5)                                  # tool_call 可能晚于 done 到达，等一下再判断
        text = r.get("text") or ""
        if r.get("called") or r.get("guarded"):
            return
        _tag = False
        if TAG_GUARD and not SAY_GUARD_RE.search(text):
            _since = r.get("prev_done_t", 0.0)
            _said = "".join(x for t0, x in getattr(self, "user_said", []) if t0 > _since)
            _tag = bool(TAG_RE.search(text)) or (bool(SING_REQ_RE.search(_said)) and len(text) > 25 and not re.search(r"[？?]", text))
        if REFUSE_GUARD and not _tag and REFUSE_RE.search(text):
            _since = r.get("prev_done_t", 0.0)
            _said = "".join(x for t0, x in getattr(self, "user_said", []) if t0 > _since)
            _tag = bool(DEV_REQ_RE.search(_said))
        if not _tag and DONE_GUARD and DONE_RE.search(text):
            _since = r.get("prev_done_t", 0.0)
            _said = "".join(x for t0, x in getattr(self, "user_said", []) if t0 > _since)
            _tag = bool(DEV_ACT_RE.search(_said))
        if not _tag and (not SAY_GUARD_RE.search(text) or CAPABILITY_RE.search(text)):
            return
        now = time.monotonic()
        if any(d.get("t0", 0) > r.get("prev_done_t", 0.0) for d in self.deleg.values()):   # 这一轮已经有委派（模型自己调的），不重复
            return
        r["guarded"] = True
        since = r.get("prev_done_t", 0.0)                         # 只取上一轮回复结束之后用户说的话，别把上一件事再派一次
        said = [x for t0, x in getattr(self, "user_said", []) if t0 > since and now - t0 < 30][-3:]
        if not said:
            # 上一轮回复之后用户没说新话：这是工具结果的转述（"客厅的灯已经帮你打开了"），不是新请求，不补委派
            return
        what = "".join(said).strip()
        log.warning("session %s say-guard: reply %r had no delegate call -> delegating %r", self.id, text[-40:], what)
        await self._delegate({"call_id": None, "arguments": {"task": what}})

    def _num_guard(self, rid, r: dict) -> None:
        now = time.monotonic()
        r["guarded"] = True
        recent = [d for d in self.deleg.values() if now - d.get("t0", 0) < 60]
        if recent and any(d.get("has_result") for d in recent):   # 后端结果已到：这是结果转述，不拦
            r["guarded"] = False
            return
        self._drop_playback("num-guard")
        if not hasattr(self, "hard_dropped"): self.hard_dropped = set()
        self.hard_dropped.add(rid)
        if len(self.hard_dropped) > 64: self.hard_dropped.pop()
        if recent:                                                # 委派了但结果还没到，模型却先说了数字：是编的，截掉，不重复委派
            log.warning("session %s num-guard: reply %r states live numbers while the delegation is still pending -> drop", self.id, r["text"][-40:])
            return
        log.warning("session %s num-guard: reply %r states live numbers without a delegate call -> drop + delegate", self.id, r["text"][-40:])
        self._start_deleg(self._num_guard_deleg(now))

    async def _num_guard_deleg(self, t_guard: float) -> None:
        task = self._cut_user()                                   # 用户这句话的转写可能还没出来：等它，再按这句话委派
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), 3)
            except Exception:  # noqa: BLE001
                pass
        said = [x for t0, x in getattr(self, "user_said", []) if t_guard - t0 < 30][-1:]
        what = "".join(said).strip() or "用户刚才问到的实时信息（天气/气温等）"
        log.warning("session %s num-guard -> delegating %r", self.id, what)
        await self._delegate({"call_id": None, "arguments": {"task": what}})

    async def _delegate(self, e: dict) -> None:
        task = self._cut_user()
        if task is not None:                                     # the client builds the task from the user's transcript: send it first
            try:
                await asyncio.wait_for(asyncio.shield(task), 3)
            except Exception:  # noqa: BLE001
                pass
        what = (e.get("arguments") or {}).get("task")
        # Claude 12-04：去掉 11-17 的"无新用户转写就拦"硬拦截——它把网关 ASR 漏转写当成"用户没说话"，误吞新请求并让模型干等（优必选 12-04 一次卡 ~80 s）。
        # 语义去重交给 thinker 分诊（有任务台账，按内容判同请求/附和）；网关只保留两条不需要理解语义的保护，旧规则仅记日志供对比。
        if e.get("call_id") is not None:
            now = time.monotonic()
            norm = re.sub(r"\W+", "", str(what or "")).lower()
            hist = [h for h in getattr(self, "deleg_hist", []) if now - h[0] < 60]
            if norm and any(n == norm and now - t < DELEG_DEBOUNCE_S for t, n in hist):
                # 防连发：同一句 delegate 几秒内原样又发（协议层重复，不会误伤新请求）
                log.warning("session %s delegate %r debounced (identical within %.0fs)", self.id, what, DELEG_DEBOUNCE_S)
                await self.engine.tool_result(e["call_id"], "同一请求刚刚已经发出，不用重复调用。", speak=False)
                return
            if len(hist) >= DELEG_MAX_PER_MIN:
                # 熔断：一分钟内委派过多，视为模型陷入循环
                log.warning("session %s delegate %r rate-limited (%d in 60s)", self.id, what, len(hist))
                await self.engine.tool_result(e["call_id"], "刚才连续发了太多请求，先等已有结果，不要再调用 delegate。", speak=False)
                return
            self.deleg_hist = hist + [(now, norm)]
            mine = [x for x in self.deleg.values() if x.get("call_id") is not None]
            if mine:
                last_d = max(mine, key=lambda x: x.get("t0", 0))
                last_u = max((t0 for t0, _ in getattr(self, "user_said", [])), default=0.0)
                if last_u < last_d.get("t0", 0) and now - last_d.get("t0", 0) < 60:
                    log.info("session %s dedup-observe: old rule would ignore %r (no new user transcript since %s); forwarded", self.id, what, last_d.get("task"))
        did = "item_" + uuid.uuid4().hex[:16]
        talker_said = ""
        try:
            rr = self.resp.get(self.cur_rid) if getattr(self, "cur_rid", None) else None
            talker_said = ((rr or {}).get("text") or getattr(self, "last_said", "") or "")[-80:]
        except Exception:  # noqa: BLE001
            pass
        self.deleg[did] = {"call_id": e["call_id"], "chunks": [], "timer": None, "task": what, "t0": time.monotonic(), "talker_said": talker_said}
        if DELEG_MODE == "model":
            self._schedule_deleg(did, "idle_timer", IDLE_UPDATE_S, self._idle_update)
        await self.send({"type": "session.delegation.created", "offset_ms": self.timeline_ms,
                         "delegation": {"id": did, "type": "delegation", "target": "client", "task": what, "talker_said": talker_said}})
        log.info("session %s delegation %s task=%r", self.id, did, what)
        self._rec({"type": "delegation", "id": did, "task": what})

    # ------------------------------------------------------------- output pump (continuous, real time)
    async def _pump(self) -> None:
        n = self.rate * FRAME_MS // 1000
        t_next = time.monotonic()
        idle = True
        while not self.closed:
            t_next += FRAME_MS / 1000
            while time.monotonic() < t_next:                   # when the first audio of a reply arrives while idle, send it at once
                if idle and self.play:                          # instead of waiting for the next 100 ms tick
                    t_next = time.monotonic(); break
                if (self.lead_s and t_next - time.monotonic() <= self.lead_s
                        and self.play_buf.size + sum(x.size for x, _ in self.play) >= n):
                    break                                       # 攒够一整帧语音就提前发，最多领先 DOWNLINK_LEAD_S（不足一帧不提前，免得补零插洞）
                await asyncio.sleep(min(0.01, max(0.0, t_next - time.monotonic())))
            while self.play_buf.size < n and self.play:
                x, rid = self.play.popleft()
                r = self.resp.get(rid)
                if r is not None and r["start_ms"] is None:
                    r["start_ms"] = self.timeline_ms
                self.play_buf = np.concatenate([self.play_buf, x]) if self.play_buf.size else x
                self._play_rid = rid
            frame = self.play_buf[:n]; self.play_buf = self.play_buf[n:]
            voiced = frame.size
            idle = voiced == 0 and not self.play
            if frame.size < n:
                frame = np.concatenate([frame, np.zeros(n - frame.size, np.int16)])
            await self.send({"type": "session.output_audio.delta", "delta": base64.b64encode(frame.tobytes()).decode()})
            if self.client_play:
                if voiced:                                     # 设备端播放：按虚拟播放时钟记账（听到了什么、字幕、回声参考）
                    _now = time.monotonic(); _st = max(_now, self.vplay_end)
                    self.vplay_end = _st + FRAME_MS / 1000
                    self.vplay_q.append((_st, frame, voiced, getattr(self, "_play_rid", None)))
                self._vplay_advance()
            else:
                self._account(frame, voiced, getattr(self, "_play_rid", None), time.monotonic())
            await self._release_text()
            self.timeline_ms += FRAME_MS

    def _account(self, frame, voiced, rid, t) -> None:
        if self.echo is not None:
            self.echo.ref(resample(frame.astype(np.float32) / 32768.0, self.rate, 16000), t)
        if voiced:
            self.last_voice_t = t
            r = self.resp.get(rid)
            if r is not None:
                r["played_s"] += voiced / self.rate
                self.last_said = r["text"][: r["released"]] or self.last_said

    def _vplay_advance(self) -> None:
        now = time.monotonic()
        while self.vplay_q and self.vplay_q[0][0] <= now:
            st, frame, voiced, rid = self.vplay_q.popleft()
            self._account(frame, voiced, rid, st)

    async def _release_text(self) -> None:
        for rid, r in list(self.resp.items()):
            if r["start_ms"] is None or r["released"] >= len(r["text"]):
                if r["done"] and r["start_ms"] is not None and r["released"] >= len(r["text"]) and not self.play and self.play_buf.size == 0 \
                        and not (self.client_play and any(q[3] == rid for q in self.vplay_q)):
                    self.resp.pop(rid, None)
                    if self.audio_done_ev:   # Claude 11-30：半双工客户端用它判断一段回复真正放完（能量静默会把回复中间的卡顿当成说完）
                        await self.send({"type": "session.output_audio.done", "response_id": str(rid)})
                continue
            if r.get("asr") is not None and not r["asr"].done():
                continue                                          # the user's words go out before the reply's
            total = len(r["text"])
            finished_audio = r["done"] and not any(p[1] == rid for p in self.play) and self.play_buf.size == 0
            if self.client_play and any(q[3] == rid for q in self.vplay_q):
                finished_audio = False                         # 设备端播放：按虚拟播放时钟，还没播完
            if finished_audio:
                upto = total
            else:
                rate = (total / r["audio_s"]) if (r["done"] and r["audio_s"] > 0) else (4.5 if CJK.search(r["text"]) else 14.0)
                upto = min(total, int((r["played_s"] + TRANSCRIPT_LEAD_MS / 1000) * rate))
            if upto > r["released"]:
                chunk = r["text"][r["released"]:upto]; r["released"] = upto
                for p in split_pieces(chunk):
                    await self.send({"type": "session.output_transcript.delta", "delta": p, "start_ms": self.timeline_ms, "end_ms": self.timeline_ms + FRAME_MS})

    async def _idle_feed(self) -> None:
        """The engine needs a steady input stream to notice silence (turn end, tool follow-ups): pad with silence when the client goes quiet."""
        z = np.zeros(1600, np.float32)
        while not self.closed:
            await asyncio.sleep(0.1)
            if time.monotonic() - self.last_client_audio > 0.3:
                self._user(z)
                await self.engine.send_audio(z)

    async def close(self, reason: str) -> None:
        if getattr(self, "echo", None) is not None and self.echo.n_frames:
            log.info("session %s echo gate final: %s", self.id, self.echo.summary())
        if self.closing:  # send() also sets closed when the socket is gone
            return
        self.closing = self.closed = True
        self._cancel_delegations()
        SESSIONS.pop(self.id, None)
        if getattr(self, "lease", None) is not None:              # 12-03 统一调度：归还位置
            asyncio.ensure_future(self.lease.release()); self.lease = None
        if getattr(self, "eng_i", None) is not None:              # 先减负载计数（Claude 11-17：放在后面会被 CancelledError 跳过，计数只增不减）
            ENG_LOAD[self.eng_i] = max(0, ENG_LOAD.get(self.eng_i, 0) - 1); self.eng_i = None
        for t in self.tasks:
            if t is not asyncio.current_task():  # _engine_events can be the caller
                t.cancel()
        try:
            await self.ws.send(json.dumps({"type": "session.closed", "reason": reason, "event_id": "ev_" + uuid.uuid4().hex[:12],
                                           "session": {"id": self.id, "status": "closed", "model": self.model, "expires_at": 0}}))
            await self.ws.close()
        except Exception:  # noqa: BLE001
            pass
        if getattr(self, "eng_i", None) is not None:
            ENG_LOAD[self.eng_i] = max(0, ENG_LOAD.get(self.eng_i, 0) - 1); self.eng_i = None
        if self.engine is not None:
            await self.engine.close()
        log.info("session %s closed (%s)", self.id, reason)
        if getattr(self, "_rec_f", None) is not None:
            self._rec({"type": "close", "reason": reason})
            try:
                self._rec_f.close(); self._rec_e.close()
            except Exception:  # noqa: BLE001
                pass
            self._rec_f = None


# 多引擎（Claude 11-17）：--engine / --bridge 可逗号分隔，按位置一一对应。
# 新会话先给第一个引擎，直到它在本网关已有 SOPHON_LIVE_PREFER_FIRST 路；之后按 (路数+1)/权重 选最小的。
# 权重 SOPHON_LIVE_ENGINE_WEIGHTS="1,0.5"（GPU4/5 硬件降频的引擎给 0.5）。单引擎时行为不变。
ENG_LOAD: dict = {}


def engine_pairs(args) -> list:
    us = [u.strip() for u in args.engine.split(",") if u.strip()]
    bs = [b.strip() for b in args.bridge.split(",") if b.strip()]
    if len(bs) == 1 and len(us) > 1:
        bs = bs * len(us)
    return list(zip(us, bs))


def pick_engine(args) -> int:
    n = len(engine_pairs(args))
    if n <= 1:
        return 0
    w = [float(x) for x in (os.environ.get("SOPHON_LIVE_ENGINE_WEIGHTS", "") or "").split(",") if x.strip()]
    w = (w + [1.0] * n)[:n]
    prefer = int(os.environ.get("SOPHON_LIVE_PREFER_FIRST", "3") or 0)
    if ENG_LOAD.get(0, 0) < prefer:
        return 0
    return min(range(n), key=lambda i: ((ENG_LOAD.get(i, 0) + 1) / max(w[i], 0.01), i))


# ── 评测：thinker 结构化回复 → talker 提示（Claude 11-19）──────────────────
RESULT_STYLE = os.environ.get("SOPHON_LIVE_RESULT_STYLE", "F1")   # 12-01 灰度转正：默认 F1
REC_DIR = os.environ.get("SOPHON_LIVE_REC_DIR", "")   # 11-22：客户会话上行音频 + 事件落盘（话轮测试集来源），见 patch 说明
_HO_RE = re.compile(r"【(说|已做|没做成|纠正|追问)】(.*?)(?=【(?:说|已做|没做成|纠正|追问)】|$)", re.S)


def parse_handoff(text: str) -> dict:
    if "【说】" not in (text or ""):
        return {}
    out = {k: v.strip().strip("。；;") for k, v in _HO_RE.findall(text)}
    for k in list(out):
        if out[k] in ("", "无", "没有", "无。"):
            out.pop(k)
    return out


def format_handoff(ho: dict, style: str, talker_said: str) -> str:
    say = ho.get("说", "")
    if style == "F1":
        return f"后端结果到了。请把下面这段话自然地说给用户听，意思、数字、名称都不要改，也不要加别的内容：\n{say}"
    lines = ["后端结果到了（只能根据这些回答，不要编造）："]
    if ho.get("已做"): lines.append(f"已经做成：{ho['已做']}")
    if ho.get("没做成"): lines.append(f"没做成：{ho['没做成']}")
    if style == "F3" and ho.get("纠正"):
        lines.append(f"注意：你刚才对用户说了“{talker_said}”，这不对——{ho['纠正']}。请顺带自然地更正。")
    lines.append(f"建议你这样说（可以按你的口吻微调，但事实、数字、名称不能变，不要加垫词）：{say}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0"); ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--engine", default="ws://127.0.0.1:8099/v1/realtime")
    ap.add_argument("--bridge", default="http://127.0.0.1:8098")
    ap.add_argument("--engine-type", choices=["v1", "v2"], default=os.environ.get("SOPHON_LIVE_ENGINE", "v1").strip().lower() or "v1",
                    help="v2: the Sophon-Realtime v2 engine; v1: a vLLM-Omni engine with the tool bridge")
    ap.add_argument("--asr", default=os.environ.get("SOPHON_LIVE_ASR", "Qwen/Qwen3-ASR-0.6B-hf"))   # "" = no input transcripts
    ap.add_argument("--path", default="/v1/live/sessions")
    ap.add_argument("--mlx-root", default=os.environ.get("SOPHON_MODELS", os.path.expanduser("~/sophon-mac/models")), help="--engine mlx: the Mac install's model directory")
    ap.add_argument("--mlx-lang", default=os.environ.get("SOPHON_LIVE_LANG", "en"), help="--engine mlx: the language the model is loaded for (zh or en)")
    ap.add_argument("--mlx-voice", default="chelsie",
                    help="--engine mlx: one of the built-in voices; with the v2 engine also a 3-12 s recording (WAV, FLAC) of the voice to clone")
    ap.add_argument("--mlx-executor", default=os.environ.get("SOPHON_MLX_EXECUTOR", ""),
                    help="--engine mlx, v2: also serve the engine's own model, with vision, as a computer-use executor (OpenAI "
                         "chat completions with images); the directory made by mac_v2/make_executor_dir.py. Off unless given")
    ap.add_argument("--mlx-executor-port", type=int, default=int(os.environ.get("SOPHON_MLX_EXECUTOR_PORT", "8782")),
                    help="--mlx-executor: the port, on 127.0.0.1")
    args = ap.parse_args()
    os.environ["SOPHON_LIVE_ENGINE"] = args.engine_type   # make_adapter / the realtime face read the engine type from here
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.engine == "mlx":                                    # the Mac engine runs in this process: load it before serving
        from .mlx_adapter import MLX_ASR_DEFAULT, MlxASR, MlxEngine
        if os.environ.get("SOPHON_MAC_VERSION", "1") == "2":       # the v2 engine in mac_v2/ (or SOPHON_MAC_V2_DIR)
            from .mlx_v2_adapter import load_v2
            load_v2(args.mlx_root, args.mlx_lang, args.mlx_voice)
            if args.mlx_executor:
                from . import mlx_executor
                mlx_executor.start(MlxEngine.brain.lm, args.mlx_executor, args.mlx_executor_port)
        else:
            MlxEngine.load(args.mlx_root, args.mlx_lang, args.mlx_voice)
        os.environ.setdefault("SOPHON_LIVE_LANG", args.mlx_lang)
        asr = MlxASR(MLX_ASR_DEFAULT if args.asr == "Qwen/Qwen3-ASR-0.6B-hf" else args.asr) if args.asr else None
    else:
        asr = ASR(args.asr) if args.asr else None
    if asr is not None:
        asr(np.zeros(16000, np.float32))                         # warm up
    asr_lock = asyncio.Lock()

    page_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    kf = os.environ.get("SOPHON_LIVE_REALTIME_KEYS_FILE", "")
    realtime_keys = {l.split("#")[0].strip() for l in open(kf)} - {""} if kf and os.path.exists(kf) else set()
    allow_origins = {o.strip().rstrip("/") for o in os.environ.get("SOPHON_LIVE_ALLOW_ORIGINS", "").split(",") if o.strip()}

    def process_request(conn, req):
        path = req.path.split("?")[0]
        if path in ("/", "/index.html") and req.headers.get("Upgrade", "").lower() != "websocket":
            try:                                                 # the test page (served from the same origin as the WebSocket)
                body = open(page_path, "rb").read()
            except OSError:
                return conn.respond(404, "Not Found\n")
            return Response(200, "OK", Headers([("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body))),
                                                ("Cache-Control", "no-cache")]), body)
        if path == "/health":
            return conn.respond(200, "ok\n")
        if path == "/v1/live/frames":
            ok = FRAME_KEY and req.headers.get("Authorization", "") == "Bearer " + FRAME_KEY
            return None if ok else conn.respond(401, "Unauthorized\n")
        if path not in (args.path, "/v1/realtime"):
            return conn.respond(404, "Not Found\n")
        if path == "/v1/realtime" and realtime_keys:              # keyed access for external evaluators (e.g. Artificial Analysis)
            auth = req.headers.get("Authorization", "")
            proto = req.headers.get("Sec-WebSocket-Protocol", "")
            key = auth[7:].strip() if auth.startswith("Bearer ") else next(
                (p.strip()[len("openai-insecure-api-key."):] for p in proto.split(",") if p.strip().startswith("openai-insecure-api-key.")), "")
            if key not in realtime_keys:
                return conn.respond(401, "Unauthorized: invalid API key\n")
        origin = req.headers.get("Origin")
        if origin and origin.rstrip("/") not in allow_origins:   # like GPT-Live: no browser connections, except our own test page
            return conn.respond(403, "Forbidden: Origin header not allowed\n")
        if API_KEYS:
            auth = req.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or auth[7:].strip() not in API_KEYS:
                return conn.respond(401, "Unauthorized\n")
        return None

    async def handler(ws):
        from urllib.parse import parse_qs, urlparse
        u = urlparse(ws.request.path)
        if u.path == "/v1/live/frames":                          # camera side channel: claim exactly one fresh session, then stream frames into it
            try:
                t = float((parse_qs(u.query).get("t") or ["0"])[0])
            except ValueError:
                t = 0.0
            s = None; t_end = time.monotonic() + FRAME_WINDOW + 2
            while time.monotonic() < t_end:
                c = [x for x in SESSIONS.values() if x.started and not x.claimed and abs(x.start_wall - t) <= FRAME_WINDOW]
                if len(c) > 1:
                    break
                if len(c) == 1 and time.time() - t > 1.5:   # wait a moment so a near-simultaneous second session would show up as ambiguous
                    s = c[0]; break
                await asyncio.sleep(0.2)
            if s is None:
                log.warning("camera claim refused (t=%.1f, %d candidates)", t, len([x for x in SESSIONS.values() if not x.claimed and abs(x.start_wall - t) <= FRAME_WINDOW]))
                await ws.send(json.dumps({"type": "error", "code": "no_unique_session"})); await ws.close(); return
            s.claimed = True
            await ws.send(json.dumps({"type": "claimed", "session": s.id}))
            log.info("camera side channel attached to %s", s.id)
            try:
                async for raw in ws:
                    if s.closed:
                        break
                    if isinstance(raw, str) and 100 < len(raw) < 400_000:
                        await s.on_frame(raw)
            except websockets.ConnectionClosed:
                pass
            return
        if u.path == "/v1/realtime":                             # OpenAI Realtime face
            s = RealtimeSession(ws, args, asr, asr_lock, resample, (parse_qs(u.query).get("model") or ["sophon-realtime"])[0])
            await s.open()
            try:
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    try:
                        ev = json.loads(raw)
                    except json.JSONDecodeError:
                        await s.error("Event is not valid JSON.", "invalid_json"); continue
                    await s.on_event(ev)
                    if s.closed:
                        break
            except websockets.ConnectionClosed:
                pass
            finally:
                await s.close()
            return
        s = LiveSession(ws, args, asr, asr_lock)
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    await s.error("invalid_json", "Event is not valid JSON."); continue
                await s.on_event(ev)
                if s.closed:
                    break
        except websockets.ConnectionClosed:
            pass
        finally:
            await s.close("client_disconnected")

    async def run():
        async with websockets.serve(handler, args.host, args.port, max_size=None, compression=None, process_request=process_request):
            log.info("Sophon Live gateway on ws://%s:%d%s -> %s", args.host, args.port, args.path, args.engine)
            await asyncio.Future()
    asyncio.run(run())


if __name__ == "__main__":
    main()

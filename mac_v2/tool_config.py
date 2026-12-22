"""Settings of the v2 tool path, read once when the engine loads.

ToolConfig holds the call decision, the result pass, the prompt and the synthesis bound. Build it with ToolConfig.from_env() (the
SOPHON_* names in ENV_FIELDS) or directly. It is immutable and is passed to every conversation; nothing reads the environment during
a turn. Without declared tools none of this is used: the engine's own reply path runs as before.

The call decision in brief (details at the fields and in v2_tools): p is the probability of <tool_call> as the first decoded token
(thinking off). p >= call_p makes the reply a call; while a call of this conversation is still unanswered, only p >=
cautious_call_force does, and call_p <= p below it is answered as talk.
"""
import os
from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class ToolConfig:
    # ---- call decision --------------------------------------------------------------------------------------------------------------
    # If <tool_call> is the argmax of the first decoded token, the reply is a call whatever p is. Otherwise p >= the band top forces
    # <tool_call> as the first token, call_p <= p < band top is the uncertain band (see call_force), and p < call_p leaves the argmax:
    # the reply is speech. A call is dispatched only when the reply is exactly one complete, valid call (v2_tools.parse_call).
    call_p: float = 0.02
    # Lowest p that makes the reply a call (SOPHON_CALL_P). With call_force None and no pending call the band top equals call_p, so every
    # p >= call_p is a call.
    call_force: Optional[float] = None
    # Top of the uncertain band [call_p, call_force) (SOPHON_CALL_FORCE). A turn in the band is decided again: as talk while a call of
    # this conversation is unanswered, otherwise with thinking on (nothing is spoken before that decision). None: no band outside a
    # pending call; inside one the band top is cautious_call_force.
    cautious_call_force: float = 0.2
    # Band top while a call of this conversation is unanswered and call_force is None, so a remark while the first call is pending does
    # not start a second one.
    think: bool = False
    # Decide with thinking on from the start in the first-token path (no environment name: not measured). Off: thinking only
    # re-decides an uncertain turn.
    decide_max_tokens: int = 384
    # Token budget of the decide pass. A call cut by the budget is never dispatched.
    decider: str = "first"
    # "first": the first decoded token decides, with thinking off (above). "thinker" (SOPHON_TOOL_DECIDER=thinker): as on the
    # GPU gateway, the turn is decoded with thinking on (reasoning effort low) and the reply after the finished thought decides;
    # nothing is spoken while the model thinks, and after </think> the first token decides between a call and speech, which is
    # spoken as it is decoded. While a call of this conversation is unanswered, a turn is decided by the first token (with
    # cautious_call_force), as with "first". On the Mac the thought costs time on every turn (thinker and speaker share one GPU).
    thinker_max_tokens: int = 1200
    # Token budget of a thinker-decided turn, thought and reply (the GPU gateway's 1200). A thought cut by it gives no call.
    call_fill: bool = False
    # Say one short line ("Let me check." / "Moment, ich schaue nach." / "我查一下。") when a call is decided, as the GPU gateway does with
    # its fixed lead-in; the response that carries it ends with the call (SOPHON_TOOL_FILL=1). It is in the turn's language
    # (tool_fill.call_lang), synthesized once per language when the engine loads and replayed from that cache. Off: nothing is
    # said before the answer to a call.
    early_fill: str = "off"
    # With call_fill: when the first decoded token is <tool_call>, the line starts while the call's arguments are still being
    # written, instead of after the complete call (SOPHON_EARLY_FILL). "N": as soon as the first N words of the question argument
    # show its language (N a positive integer); "first": at once, in the conversation's language; anything else, "off" (default),
    # "0", "false", "no", "none", empty or a negative number included: after the complete call (early_words). Only a
    # line cached at load is played early. A call that then does not parse is followed by the fixed fallback reply.
    promise_call: str = "off"
    # A call the model writes after a spoken lead-in is taken (SOPHON_PROMISE_CALL; v2_tools, lookup_promise). "1": when speech
    # has started and the model then writes <tool_call>, and the words before it are a lead-in ("Let me check that for you.",
    # lookup_promise.lead_in), the lead-in is spoken to its end and the call is taken instead of dropped. Nothing is ever forced:
    # a reply without a call stays a reply. Not while a call of the conversation is unanswered. Any other value (default "off"):
    # the first token decides, and words before a call end the turn without the call.

    # ---- result pass ----------------------------------------------------------------------------------------------------------------
    result_max_tokens: int = 240
    # Token budget of the pass that turns a tool result into speech.
    result_max_chars: int = 6000
    # Characters of a tool result shown to the model; the rest is dropped.
    format_with_schema: bool = True
    # Render the result pass with the same tool schema as the decide pass, so the two share a prompt prefix (SOPHON_FMT_SCHEMA; "1" on,
    # anything else off).

    # ---- prompt ---------------------------------------------------------------------------------------------------------------------
    guide: Optional[str] = None
    # Text that ends the system prompt. None: v2_tools.GUIDE. A deployment may replace it (SOPHON_TOOL_GUIDE_FILE: a UTF-8 file).

    # ---- synthesis ------------------------------------------------------------------------------------------------------------------
    tts_frame_cap: bool = False
    # Also bound every utterance by the per-language frames-per-character table (tts_text.TTS_FRAME_CAP), below the release bound
    # 12 * characters + 60 that always applies on the tool path (SOPHON_TTS_FRAME_CAP=1).

    # ---- conversation ---------------------------------------------------------------------------------------------------------------
    unanswered_ttl_s: float = 180.0
    # A call nobody answered stops counting as pending (cautious decisions) after this many seconds.

    def __post_init__(self):
        for name in ("call_p", "cautious_call_force"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.call_force is not None and not 0.0 <= self.call_force <= 1.0:
            raise ValueError("call_force must be between 0 and 1")
        if self.decider not in ("first", "thinker"):
            raise ValueError("decider must be first or thinker")
        for name in ("decide_max_tokens", "thinker_max_tokens", "result_max_tokens", "result_max_chars"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.unanswered_ttl_s < 0:
            raise ValueError("unanswered_ttl_s must not be negative")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ToolConfig":
        """ToolConfig from the environment (or `env`). Unset names keep the defaults. Boolean names are on only when set to "1"."""
        env = os.environ if env is None else env
        kw = {}
        for name, field, kind in ENV_FIELDS:
            v = env.get(name)
            if v is None:
                continue
            if kind is bool:
                kw[field] = v == "1"
            elif kind is float:
                if v.strip():
                    kw[field] = float(v)
            elif v:
                kw[field] = v
        path = env.get(GUIDE_FILE_ENV)
        if path:
            with open(path, encoding="utf-8") as f:
                kw["guide"] = f.read().strip() or None
        return cls(**kw)


# environment name -> ToolConfig field, value kind
ENV_FIELDS = (
    ("SOPHON_CALL_P", "call_p", float),
    ("SOPHON_CALL_FORCE", "call_force", float),
    ("SOPHON_TOOL_DECIDER", "decider", str),
    ("SOPHON_TOOL_FILL", "call_fill", bool),
    ("SOPHON_EARLY_FILL", "early_fill", str),
    ("SOPHON_PROMISE_CALL", "promise_call", str),
    ("SOPHON_FMT_SCHEMA", "format_with_schema", bool),
    ("SOPHON_TTS_FRAME_CAP", "tts_frame_cap", bool),
)
GUIDE_FILE_ENV = "SOPHON_TOOL_GUIDE_FILE"     # file whose text becomes ToolConfig.guide


def early_words(value):
    """ToolConfig.early_fill as the number of question words the early line waits for: 0 for "first", N for a positive integer,
    None (off) for anything else ("off", "0", "false", "no", "none", "", a negative number, a word)."""
    v = str(value).strip().lower()
    if v == "first":
        return 0
    try:
        n = int(v)
    except ValueError:
        return None
    return n if n > 0 else None


def promise_mode(value):
    """ToolConfig.promise_call as "lead" ("1") or None (anything else: off)."""
    return "lead" if str(value).strip() == "1" else None

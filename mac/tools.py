"""Tool calling for the Mac engine (pure Python, no MLX imports, so it can be tested on its own).

The thinker writes tool calls in the Qwen/Hermes format: <tool_call>{"name": ..., "arguments": {...}}</tool_call>. This is the behaviour of the CUDA plugin's tools.py in this repository (tag/plugin/sophon_realtime/tools.py), kept in step with it and limited to what the engine needs.
- cut_tool(): what may be spoken: everything before the first <tool_call> (a partial "<too" at the end is held back while streaming).
- parse_tool_calls(): the calls themselves, parsed from the full thinker text when the reply finishes.
- normalize_tools(): OpenAI Realtime or Chat Completions style tool definitions, as Chat Completions style (what chat templates expect).
- flatten(): fallback for chat templates that do not render `tools=` (tools go into the system text, calls and results become plain text)."""
from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections.abc import Mapping

TC_OPEN, TC_CLOSE = "<tool_call>", "</tool_call>"
_RE_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
MAX_STEPS = 3                      # at most this many call -> result -> reply rounds per user turn

# How the system prompt asks for tool calls. "first" (default): the call comes before any spoken words. Asked to say a short phrase
# first and then call ("leadin", the CUDA plugins' wording), the 32B usually ends its turn after the phrase. Measured on a Mac Studio
# (M5 Max) with a 10k-character client prompt: P(<tool_call>) right after "Let me check that." 6e-6 to 9e-4 across prompts, against
# P(<|im_end|>) 0.80 to 0.998; 5 of 44 lookups called. With "first": 30 of 30 lookups called, 0 of 30 small-talk turns. Changing only
# "listed above" to "listed below" in the old wording helped little (7 of 30). SOPHON_TOOL_STYLE=leadin restores the old wording.
SYS_TOOL_LEADIN = {
    "zh": "你可以调用上面列出的工具。需要用工具时：先用一句很短的口语告诉用户你要做什么（比如“我帮你查一下”），然后立刻按格式输出工具调用；"
          "工具名、参数和格式都不会被念出来，也不要在口语里复述它们。拿到工具结果后，用一两句自然的口语把结果告诉用户。"
          "闲聊或你自己就能回答的问题，不要调用工具。",
    "en": "You can call the tools listed above. When you need one: first say one very short spoken phrase about what you're doing "
          "(e.g. \"Let me check that\"), then immediately output the tool call in the required format; the tool name, arguments and format "
          "are never spoken, so don't repeat them out loud. When the tool result comes back, tell the user the result in one or two natural "
          "spoken sentences. For chit-chat or anything you can answer yourself, don't call a tool.",
}
SYS_TOOL_FIRST = {
    "zh": "你可以调用下面列出的工具。需要用工具时：立刻按格式输出工具调用，作为回复的第一个内容，在说任何话之前。"
          "工具名、参数和格式都不会被念出来。拿到工具结果后，用一两句自然的口语把结果告诉用户。闲聊或你自己就能回答的问题，不要调用工具。",
    "en": "You can call the tools listed below. When you need one, output the tool call in the required format immediately, as the very first "
          "thing in your reply, before any spoken words. The tool name, arguments and "
          "format are never spoken. When the tool result comes back, tell the user the result in one or two natural spoken sentences. "
          "For chit-chat or anything you can answer yourself, don't call a tool.",
}
SYS_TOOL = SYS_TOOL_LEADIN if os.environ.get("SOPHON_TOOL_STYLE", "first") == "leadin" else SYS_TOOL_FIRST

WAIT = "<wait>"                    # the model's "nothing to say right now": the reply stays silent


def cut_tool(text: str, final: bool = False) -> str:
    """The part of the thinker text that may be spoken: up to the first <tool_call>. While streaming (final False) a trailing prefix of "<tool_call>" (for example "<to") is held back until the next characters show whether it is a call. A reply that starts with <wait>
    is silent; while streaming, a prefix of it is held back too."""
    head = text.lstrip()
    if head.startswith(WAIT) or (not final and head and WAIT.startswith(head)):
        return ""
    text = text.replace(WAIT, "")
    i = text.find(TC_OPEN)
    if i >= 0:
        return text[:i]
    if not final:
        for k in range(len(TC_OPEN) - 1, 0, -1):
            if text.endswith(TC_OPEN[:k]):
                return text[:-k]
    return text


def has_tool(text: str) -> bool:
    return TC_OPEN in text


def _loads(s: str):
    s = s.strip()
    try:
        return json.loads(s)
    except ValueError:
        pass
    i, j = s.find("{"), s.rfind("}")            # trailing junk or a missing close tag: try the outermost {...}
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except ValueError:
            return None
    return None


_INT = re.compile(r"[+-]?\d{1,18}", re.ASCII)                     # ASCII digits only; 19 or more digits stay text
_NUM = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", re.ASCII)
NUM_MAX_DIGITS = 18          # number text with more digits stays as written (a float would round it)


def _fit(v, schema):
    """One argument value in the type its schema declares, where the thinker's JSON gave it in another: a number for a string
    parameter becomes its digits (a zip code 19122 must reach the tool as "19122"), "true" / "false" in any case for a boolean
    become booleans, digit text for an integer or number becomes a number (ASCII digits, at most 18 of them, and a finite value;
    other text stays as written). Arrays and objects are fitted item by item and
    property by property. Anything else is left as written."""
    ty = schema.get("type") if isinstance(schema, Mapping) else None
    if ty == "string" and isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    if ty == "boolean" and isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    if ty == "integer" and isinstance(v, str) and _INT.fullmatch(v.strip()):
        return int(v.strip())
    if ty == "number" and isinstance(v, str) and _NUM.fullmatch(v.strip()):
        s = v.strip()
        if _INT.fullmatch(s):
            return int(s)
        f = float(s)
        if math.isfinite(f) and sum(c.isdigit() for c in s.split("e")[0].split("E")[0]) <= NUM_MAX_DIGITS:
            return f                 # "1e999" (infinity) is not JSON, and long digit text would be rounded: both stay text
    if ty == "array" and isinstance(v, list):
        return [_fit(x, schema.get("items")) for x in v]
    if ty == "object" and isinstance(v, Mapping):
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        return {k: _fit(x, props.get(k)) for k, x in v.items()}
    return v


def fit_args(name: str, args: dict, tools) -> dict:
    """`args` of a call to `name` with each declared parameter in its schema type (_fit). Parameters the schema does not list,
    calls to a function that is not in `tools` (normalize_tools output) and calls without tools are returned unchanged."""
    fn = next((t["function"] for t in tools or [] if t.get("function", {}).get("name") == name), None)
    params = (fn or {}).get("parameters")
    if not isinstance(params, Mapping) or not isinstance(params.get("properties"), Mapping):
        return args
    return _fit(args, {"type": "object", "properties": params["properties"]})


def parse_tool_calls(text: str, tools=None) -> list[dict]:
    """[{"id", "name", "arguments": dict}] for every well-formed call in the thinker text. With `tools` (normalize_tools output),
    the arguments follow the declared parameter types (fit_args)."""
    out = []
    for m in _RE_CALL.finditer(text or ""):
        j = _loads(m.group(1))
        if not isinstance(j, Mapping) or not isinstance(j.get("name"), str):
            continue
        args = j.get("arguments", j.get("parameters", {}))
        if isinstance(args, str):
            args = _loads(args) or {}
        args = dict(args) if isinstance(args, Mapping) else {}
        out.append({"id": "call_" + uuid.uuid4().hex[:12], "name": j["name"], "arguments": fit_args(j["name"], args, tools)})
    return out


def normalize_tools(tools) -> list[dict]:
    """Accept OpenAI Realtime style ({"type": "function", "name", "description", "parameters"}) or Chat Completions style ({"type": "function", "function": {...}}); return Chat Completions style."""
    out = []
    for t in tools or []:
        if not isinstance(t, Mapping):
            continue
        f = t.get("function") if isinstance(t.get("function"), Mapping) else t
        if not isinstance(f.get("name"), str):
            continue
        fn = {"name": f["name"]}
        if f.get("description"):
            fn["description"] = f["description"]
        fn["parameters"] = f.get("parameters") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out


def tool_block(tools: list[dict]) -> str:
    lines = ["# Tools", "", "You may call one or more functions to assist with the user query.", "",
             "You are provided with function signatures within <tools></tools> XML tags:", "<tools>"]
    lines += [json.dumps(t, ensure_ascii=False) for t in tools]
    lines += ["</tools>", "", "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",
              "<tool_call>", '{"name": <function-name>, "arguments": <args-json-object>}', "</tool_call>"]
    return "\n".join(lines)


def flatten(messages: list[dict], tools: list[dict]) -> list[dict]:
    """For templates without tool support: the text the Qwen template would produce, built by hand."""
    out = []
    for m in messages:
        m = dict(m)
        if m["role"] == "system":
            m["content"] = f'{m["content"]}\n\n{tool_block(tools)}'
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls = "\n".join(f'{TC_OPEN}\n{json.dumps({"name": c["function"]["name"], "arguments": c["function"]["arguments"]}, ensure_ascii=False)}\n{TC_CLOSE}'
                              for c in m.pop("tool_calls"))
            m["content"] = (m.get("content") or "") + ("\n" if m.get("content") else "") + calls
        elif m["role"] == "tool":
            m = {"role": "user", "content": f'<tool_response>\n{m["content"]}\n</tool_response>'}
        out.append(m)
    return out

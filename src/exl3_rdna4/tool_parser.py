#!/usr/bin/env python3
"""Qwen4 chat/tool prompt formatting and incremental <think>/<tool_call> stream parser."""
from __future__ import annotations

import json
import re
import uuid

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_TOOL_RESP_OPEN = "<tool_response>"
_TOOL_RESP_CLOSE = "</tool_response>"

_VALID_EFFORTS = ("off", "none", "low", "medium", "high", "xhigh")
_EFFORT_MAP = {
    "off": "off",
    "none": "off",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
}

_XML_FUNC_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)
_JSON_NUM_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")


def normalize_reasoning_effort(
    reasoning_effort: str | None = "off",
    enable_thinking: bool | None = None,
) -> str:
    """Validate and normalize OpenAI-compatible reasoning_effort to Qwen4 effort levels."""
    effort = (reasoning_effort or "off").strip().lower()
    if effort not in _VALID_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {_VALID_EFFORTS}")
    mapped = _EFFORT_MAP[effort]
    if enable_thinking is not None:
        if not enable_thinking:
            return "off"
        return "high" if mapped == "off" else mapped
    return mapped


def is_reasoning_enabled(
    reasoning_effort: str | None = "off",
    enable_thinking: bool | None = None,
) -> bool:
    """Return True when Qwen4 thinking mode should be enabled."""
    return normalize_reasoning_effort(reasoning_effort, enable_thinking) != "off"


def extract_text_content(content) -> str:
    """Extract plain text from OpenAI string, null, or text-part array content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                raise ValueError("content array items must be objects")
            kind = item.get("type")
            if kind in ("text", "input_text"):
                text = item.get("text")
                if not isinstance(text, str):
                    raise ValueError("text content part must have a string 'text' field")
                parts.append(text)
            else:
                raise ValueError(f"unsupported content part type: {kind!r}")
        return "".join(parts)
    raise ValueError("message content must be a string, null, or list of text parts")


def _format_tools_segments(tools: list[dict]) -> list[tuple[bool, str]]:
    """Format OpenAI tool schemas into Qwen4 native <tools>...</tools> segments.

    Emits <tool_call> and </tool_call> as Qwen4 special tokens (ids 248058/248059)
    so the model sees the exact control token IDs it was post-trained to emit.
    """
    lines = []
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
            norm = t
        elif isinstance(t, dict) and "function" in t:
            norm = {"type": "function", "function": t["function"]}
        else:
            norm = {"type": "function", "function": t}
        lines.append(json.dumps(norm, ensure_ascii=False))
    head = (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        + "\n".join(lines)
        + "\n</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
    )
    body = (
        "\n<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
    )
    return [(False, head), (True, _TOOL_OPEN), (False, body), (True, _TOOL_CLOSE)]


def _format_tools_block(tools: list[dict]) -> str:
    """Plain-string helper returning Qwen4 <tools>...</tools> instructions."""
    return "".join(txt for _, txt in _format_tools_segments(tools))


def _format_assistant_tool_call_body(tc: dict) -> str:
    """Format a single OpenAI assistant tool_call dict into Qwen4 <function=...> XML."""
    fn = tc.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise ValueError("assistant tool_call must include function.name")
    raw_args = fn.get("arguments", "{}")
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if stripped:
            try:
                args_val = json.loads(stripped)
            except ValueError:
                args_val = raw_args
        else:
            args_val = {}
    elif isinstance(raw_args, dict):
        args_val = raw_args
    else:
        raise ValueError("tool_call function.arguments must be a JSON string or object")

    if isinstance(args_val, dict):
        param_lines: list[str] = []
        for k, v in args_val.items():
            val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            param_lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
        if param_lines:
            return f"<function={fn['name']}>\n" + "\n".join(param_lines) + "\n</function>"
        return f"<function={fn['name']}>\n</function>"

    return f"<function={fn['name']}>\n{args_val}\n</function>"


def _format_assistant_tool_call(tc: dict) -> str:
    """Format a single OpenAI assistant tool_call dict into <tool_call> XML."""
    return f"{_TOOL_OPEN}\n{_format_assistant_tool_call_body(tc)}\n{_TOOL_CLOSE}"


def build_qwen_segments(
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str | None = "off",
    *,
    enable_thinking: bool | None = None,
) -> list[tuple[bool, str]]:
    """Build (is_special_token, text) segments for Qwen4 chat/tool prompts.

    Keeping control markers separate from literal text prevents user-supplied
    strings like '<|im_end|>' from being tokenized as protocol markers.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")

    effort = normalize_reasoning_effort(reasoning_effort, enable_thinking)
    thinking = effort != "off"
    segments: list[tuple[bool, str]] = []

    def add_special(tok: str) -> None:
        segments.append((True, tok))

    def add_plain(txt: str) -> None:
        if txt:
            segments.append((False, txt))

    def add_turn(role: str, body_parts: list[tuple[bool, str]]) -> None:
        add_special("<|im_start|>")
        add_plain(role + "\n")
        for is_sp, txt in body_parts:
            if is_sp:
                add_special(txt)
            else:
                add_plain(txt)
        add_special("<|im_end|>")
        add_plain("\n")

    # Emit Qwen4's native preamble system turn (reasoning effort + tools),
    # then emit user system/developer messages matching Qwen4's Jinja template.
    preamble_parts: list[tuple[bool, str]] = [(False, f"Reasoning effort is set to {effort}.")]
    if tools:
        preamble_parts.append((False, "\n\n"))
        preamble_parts.extend(_format_tools_segments(tools))
    add_turn("system", preamble_parts)

    idx = 0
    while idx < len(messages) and isinstance(messages[idx], dict) and messages[idx].get("role") in ("system", "developer"):
        txt = extract_text_content(messages[idx].get("content"))
        if txt:
            add_turn("system", [(False, txt)])
        idx += 1

    if idx >= len(messages):
        raise ValueError("messages must include at least one non-system turn")

    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if not isinstance(msg, dict):
            raise ValueError("each message must be an object")
        role = msg.get("role")

        if role == "user":
            text = extract_text_content(msg.get("content"))
            add_turn("user", [(False, text)])
            idx += 1
        elif role == "assistant":
            parts: list[tuple[bool, str]] = []
            if not thinking:
                parts.append((True, _THINK_OPEN))
                parts.append((True, _THINK_CLOSE))
            text = extract_text_content(msg.get("content"))
            tool_calls = msg.get("tool_calls")
            if tool_calls is not None and not isinstance(tool_calls, list):
                raise ValueError("assistant tool_calls must be a list")
            has_body = False
            if text:
                parts.append((False, text))
                has_body = True
            if tool_calls:
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        raise ValueError("each tool_call must be an object")
                    if has_body:
                        parts.append((False, "\n"))
                    parts.append((True, _TOOL_OPEN))
                    parts.append((False, "\n" + _format_assistant_tool_call_body(tc) + "\n"))
                    parts.append((True, _TOOL_CLOSE))
                    has_body = True
            add_turn("assistant", parts)
            idx += 1
        elif role == "tool":
            # Qwen4 native template emits each tool result in its own <|im_start|>tool turn.
            tcontent = extract_text_content(msg.get("content"))
            add_turn("tool", [(False, f"{tcontent}\n")])
            idx += 1
        elif role in ("system", "developer"):
            text = extract_text_content(msg.get("content"))
            add_turn("system", [(False, text)])
            idx += 1
        else:
            raise ValueError(f"unsupported message role: {role!r}")

    # Open the final assistant generation prefix.
    add_special("<|im_start|>")
    add_plain("assistant\n")
    if not thinking:
        add_special(_THINK_OPEN)
        add_special(_THINK_CLOSE)

    return segments


def format_qwen_messages(
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str | None = "off",
    *,
    enable_thinking: bool | None = None,
) -> str:
    """Format OpenAI-compatible messages into a Qwen4 chat prompt string."""
    segments = build_qwen_segments(
        messages,
        tools=tools,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )
    return "".join(txt for _, txt in segments)


def render_qwen_ids(
    tokenizer,
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str | None = "off",
    *,
    enable_thinking: bool | None = None,
) -> list[int]:
    """Tokenize Qwen4 messages while keeping control markers isolated from literal text."""
    segments = build_qwen_segments(
        messages,
        tools=tools,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )
    ids: list[int] = []
    for is_special, text in segments:
        if is_special:
            ids.append(tokenizer.single_id(text))
        else:
            ids.extend(tokenizer.encode(text, encode_special_tokens=False)[0].tolist())
    return ids


# ---------------------------------------------------------------------------
# Raon-1-nano ChatML / thinking / XML tool-calling formatter
# Matches KRAFTON/Raon-1-nano/chat_template.jinja exactly.
# ---------------------------------------------------------------------------
_RAON_TOOLS_FOOTER = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)


def _raon_format_tool_call_xml(tc: dict) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise ValueError("assistant tool_call must include function.name")
    out = f"<function={fn['name']}>\n"
    raw_args = fn.get("arguments")
    if raw_args is not None:
        if isinstance(raw_args, str):
            stripped = raw_args.strip()
            if stripped:
                try:
                    args_val = json.loads(stripped)
                except ValueError:
                    args_val = {}
            else:
                args_val = {}
        elif isinstance(raw_args, dict):
            args_val = raw_args
        else:
            raise ValueError("tool_call function.arguments must be a JSON string or object")
        for args_name, args_value in args_val.items():
            val_str = args_value if isinstance(args_value, str) else json.dumps(args_value, ensure_ascii=False)
            out += f"<parameter={args_name}>\n{val_str}\n</parameter>\n"
    out += "</function>\n</tool_call>"
    return out


def build_raon_segments(
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    enable_thinking: bool = True,
    truncate_history_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> list[tuple[bool, str]]:
    """Build (is_special_token, text) segments matching KRAFTON/Raon-1-nano/chat_template.jinja."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("No messages provided.")

    segments: list[tuple[bool, str]] = []

    def add_special(tok: str) -> None:
        segments.append((True, tok))

    def add_plain(txt: str) -> None:
        if txt:
            segments.append((False, txt))

    def _norm_role(msg: dict) -> str:
        role = msg.get("role")
        return "system" if role == "developer" else role

    # Leading system + tools turn
    first_role = _norm_role(messages[0])
    if tools and isinstance(tools, list):
        add_special("<|im_start|>")
        tools_lines = ["system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"]
        for tool in tools:
            tools_lines.append("\n" + json.dumps(tool, ensure_ascii=False))
        tools_lines.append("\n</tools>" + _RAON_TOOLS_FOOTER)
        if first_role == "system":
            sys_content = extract_text_content(messages[0].get("content")).strip()
            if sys_content:
                tools_lines.append("\n\n" + sys_content)
        add_plain("".join(tools_lines))
        add_special("<|im_end|>")
        add_plain("\n")
    elif first_role == "system":
        sys_content = extract_text_content(messages[0].get("content")).strip()
        add_special("<|im_start|>")
        add_plain("system\n" + sys_content)
        add_special("<|im_end|>")
        add_plain("\n")

    # Find last_query_index for truncate_history_thinking
    last_query_index = len(messages) - 1
    multi_step_tool = True
    for i in range(len(messages) - 1, -1, -1):
        if multi_step_tool and _norm_role(messages[i]) == "user":
            c = extract_text_content(messages[i].get("content")).strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                multi_step_tool = False
                last_query_index = i

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError("each message must be an object")
        role = _norm_role(msg)
        content = extract_text_content(msg.get("content")).strip()
        if role == "system":
            if i != 0:
                add_special("<|im_start|>")
                add_plain("system\n" + content)
                add_special("<|im_end|>")
                add_plain("\n")
        elif role == "user":
            add_special("<|im_start|>")
            add_plain("user\n" + content)
            add_special("<|im_end|>")
            add_plain("\n")
        elif role == "assistant":
            reasoning_content = ""
            if isinstance(msg.get("reasoning_content"), str):
                reasoning_content = msg["reasoning_content"]
            elif content.startswith("<think>") and "</think>" in content:
                head, tail = content.split("</think>", 1)
                reasoning_content = head[7:].strip("\n")
                content = tail.lstrip("\n")
            preserve_reasoning = (not truncate_history_thinking) or (i > last_query_index)
            add_special("<|im_start|>")
            add_plain("assistant\n")
            if preserve_reasoning and reasoning_content.strip():
                add_plain("<think>\n" + reasoning_content.strip() + "\n</think>\n\n")
            else:
                add_plain("<think></think>\n\n")
            add_plain(content)
            tool_calls = msg.get("tool_calls")
            if tool_calls and isinstance(tool_calls, list):
                for j, tc in enumerate(tool_calls):
                    prefix = ("\n\n<tool_call>\n" if content.strip() else "<tool_call>\n") if j == 0 else "\n<tool_call>\n"
                    add_plain(prefix + _raon_format_tool_call_xml(tc))
            add_special("<|im_end|>")
            add_plain("\n")
        elif role == "tool":
            prev_role = _norm_role(messages[i - 1]) if i > 0 else None
            next_role = _norm_role(messages[i + 1]) if i + 1 < len(messages) else None
            if i > 0 and prev_role != "tool":
                add_special("<|im_start|>")
                add_plain("user")
            add_plain("\n<tool_response>\n" + content + "\n</tool_response>")
            if i == len(messages) - 1 or next_role != "tool":
                add_special("<|im_end|>")
                add_plain("\n")
        else:
            raise ValueError(f"Unexpected message role: {role!r}")

    if add_generation_prompt:
        add_special("<|im_start|>")
        if enable_thinking:
            add_plain("assistant\n<think>\n")
        else:
            add_plain("assistant\n<think></think>\n\n")

    return segments


def format_raon_messages(
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    enable_thinking: bool = True,
    truncate_history_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """Format OpenAI-compatible messages into a Raon-1-nano chat prompt string."""
    segments = build_raon_segments(
        messages,
        tools=tools,
        enable_thinking=enable_thinking,
        truncate_history_thinking=truncate_history_thinking,
        add_generation_prompt=add_generation_prompt,
    )
    return "".join(txt for _, txt in segments)


def render_raon_ids(
    tokenizer,
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    enable_thinking: bool = True,
    truncate_history_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Tokenize Raon-1-nano messages while keeping control markers isolated from literal text."""
    segments = build_raon_segments(
        messages,
        tools=tools,
        enable_thinking=enable_thinking,
        truncate_history_thinking=truncate_history_thinking,
        add_generation_prompt=add_generation_prompt,
    )
    ids: list[int] = []
    for is_special, text in segments:
        if is_special:
            ids.append(tokenizer.single_id(text))
        else:
            ids.extend(tokenizer.encode(text, encode_special_tokens=False)[0].tolist())
    return ids


def _partial_tag_suffix_len(buf: str, tags: tuple[str, ...]) -> int:
    """Return length of longest suffix of buf that is a strict prefix of any tag."""
    max_len = min(len(buf), max(len(t) for t in tags) - 1)
    for k in range(max_len, 0, -1):
        suffix = buf[-k:]
        for tag in tags:
            if len(tag) > k and tag.startswith(suffix):
                return k
    return 0


class QwenStreamParser:
    """Incremental parser for Qwen4 <think>...</think> and <tool_call>...</tool_call> blocks."""

    _STATE_NORMAL = 0
    _STATE_THINK = 1
    _STATE_TOOL = 2

    def __init__(self, *, initial_thinking: bool = False) -> None:
        self._state = self._STATE_THINK if initial_thinking else self._STATE_NORMAL
        self._buf = ""
        self._tool_index = 0

    @staticmethod
    def _coerce_xml_param_value(raw_val: str):
        val = raw_val
        if val.startswith("\r\n"):
            val = val[2:]
        elif val.startswith("\n"):
            val = val[1:]
        if val.endswith("\r\n"):
            val = val[:-2]
        elif val.endswith("\n"):
            val = val[:-1]

        s = val.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                return json.loads(s)
            except ValueError:
                return val
        if s in ("true", "false", "null"):
            return json.loads(s)
        if _JSON_NUM_RE.fullmatch(s):
            try:
                return json.loads(s)
            except ValueError:
                return val
        return val

    def _make_tool_call_event(self, name: str, args_str: str) -> dict:
        idx = self._tool_index
        self._tool_index += 1
        return {
            "type": "tool_call",
            "index": idx,
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "name": name,
            "arguments": args_str,
        }

    def _parse_tool_payload(self, raw: str) -> dict:
        stripped = raw.strip()
        fn_match = _XML_FUNC_RE.search(stripped)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            if fn_name:
                fn_body = fn_match.group(2)
                args_dict: dict = {}
                for pm in _XML_PARAM_RE.finditer(fn_body):
                    pname = pm.group(1).strip()
                    if pname:
                        args_dict[pname] = self._coerce_xml_param_value(pm.group(2))
                return self._make_tool_call_event(
                    fn_name,
                    json.dumps(args_dict, ensure_ascii=False),
                )

        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None

        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"]:
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            return self._make_tool_call_event(obj["name"], args_str)
        # Malformed payload or missing function name: fall back to plain content cleanly.
        return {"type": "content", "text": f"{_TOOL_OPEN}{raw}{_TOOL_CLOSE}"}

    def feed(self, text: str) -> list[dict]:
        """Consume a streamed text chunk and return structured delta events."""
        if not text:
            return []
        self._buf += text
        events: list[dict] = []

        while self._buf:
            if self._state == self._STATE_NORMAL:
                i_think = self._buf.find(_THINK_OPEN)
                i_tool = self._buf.find(_TOOL_OPEN)
                candidates = [(pos, kind) for pos, kind in ((i_think, "think"), (i_tool, "tool")) if pos != -1]
                if candidates:
                    pos, kind = min(candidates, key=lambda x: x[0])
                    if pos > 0:
                        events.append({"type": "content", "text": self._buf[:pos]})
                    if kind == "think":
                        self._buf = self._buf[pos + len(_THINK_OPEN):]
                        self._state = self._STATE_THINK
                    else:
                        self._buf = self._buf[pos + len(_TOOL_OPEN):]
                        self._state = self._STATE_TOOL
                    continue

                hold = _partial_tag_suffix_len(self._buf, (_THINK_OPEN, _TOOL_OPEN))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append({"type": "content", "text": self._buf[:emit_len]})
                    self._buf = self._buf[emit_len:]
                break

            elif self._state == self._STATE_THINK:
                end = self._buf.find(_THINK_CLOSE)
                if end != -1:
                    if end > 0:
                        events.append({"type": "reasoning", "text": self._buf[:end]})
                    self._buf = self._buf[end + len(_THINK_CLOSE):]
                    self._state = self._STATE_NORMAL
                    continue

                hold = _partial_tag_suffix_len(self._buf, (_THINK_CLOSE,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append({"type": "reasoning", "text": self._buf[:emit_len]})
                    self._buf = self._buf[emit_len:]
                break

            else:  # _STATE_TOOL
                end = self._buf.find(_TOOL_CLOSE)
                if end != -1:
                    raw = self._buf[:end]
                    self._buf = self._buf[end + len(_TOOL_CLOSE):]
                    self._state = self._STATE_NORMAL
                    events.append(self._parse_tool_payload(raw))
                    continue
                break

        return events

    def finalize(self) -> list[dict]:
        """Flush any buffered text at end of stream."""
        events: list[dict] = []
        if self._buf:
            if self._state == self._STATE_THINK:
                events.append({"type": "reasoning", "text": self._buf})
            elif self._state == self._STATE_TOOL:
                events.append({"type": "content", "text": f"{_TOOL_OPEN}{self._buf}"})
            else:
                events.append({"type": "content", "text": self._buf})
            self._buf = ""
        self._state = self._STATE_NORMAL
        return events

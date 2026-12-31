"""Action parser and validator for weak local models (JSON + native XML)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Sequence

from .schema import Action, ActionError, ToolSpec

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_XML_CALL_RE = re.compile(
    r"<(?:tool_call|\|tool_call_start\|)>\s*(.*?)\s*</(?:tool_call|\|tool_call_end\|)>",
    re.DOTALL,
)
_XML_FUNC_RE = re.compile(r"<function\s*=\s*([^>\n]+?)\s*>", re.DOTALL)
_XML_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([^>\n]+?)\s*>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
_TOOL_ALIASES = {
    "calculate": "calculator",
    "calc": "calculator",
    "math": "calculator",
    "read": "read_file",
    "open": "read_file",
    "open_file": "read_file",
    "readfile": "read_file",
    "search": "search_files",
    "find": "search_files",
    "grep": "search_files",
    "searchfile": "search_files",
    "time": "system_info",
    "clock": "system_info",
    "date": "system_info",
    "now": "system_info",
    "get_time": "system_info",
    "disk": "system_info",
    "disk_space": "system_info",
    "free_space": "system_info",
    "drive_space": "system_info",
    "storage": "system_info",
    "check_disk": "system_info",
    "disk_usage": "system_info",
    "sysinfo": "system_info",
    "system": "system_info",
    "browser": "open_url",
    "open_browser": "open_url",
    "open_chrome": "open_url",
    "open_website": "open_url",
    "search_web": "open_url",
    "youtube": "open_url",
    "desktop_control": "desktop",
    "computer": "desktop",
    "gui": "desktop",
    "write": "write_note",
    "save": "write_note",
    "save_note": "write_note",
    "note": "write_note",
}
_ARG_ALIASES = {
    "calculator": {"expr": "expression", "formula": "expression"},
    "read_file": {"file": "path", "filename": "path"},
    "search_files": {"q": "query", "text": "query", "folder": "path"},
    "system_info": {"type": "query", "topic": "query", "drive": "path", "disk": "path"},
    "open_url": {"q": "query", "search": "query", "link": "url", "app": "browser", "engine": "site"},
    "desktop": {
        "program": "app",
        "application": "app",
        "title": "window",
        "target": "text",
        "label": "text",
        "message": "text",
        "key": "keys",
        "hotkey": "keys",
        "button_text": "text",
        "to": "contact",
        "recipient": "contact",
        "person": "contact",
        "actions": "steps",
        "content": "text",
    },
    "write_note": {"file": "path", "filename": "path", "text": "content"},
}


def _normalize_tool_name(name: str) -> str:
    key = name.strip().lower()
    return _TOOL_ALIASES.get(key, key)


def extract_json_object(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        raise ActionError("empty model output")
    candidates = [raw]
    for match in _FENCE_RE.finditer(raw):
        candidates.append(match.group(1).strip())
    for start_match in re.finditer(r"\{", raw):
        candidates.append(raw[start_match.start():])
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                obj, _end = decoder.raw_decode(attempt.lstrip())
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj
    raise ActionError("could not parse a JSON object")


_PLACEHOLDER_TOOLS = {"tool_name", "tool", "name", "function_name", "example_tool", "value"}
_PLACEHOLDER_PARAMS = {"parameter_name", "param_name", "argument_name", "example_param"}


def _validate_call(
    tool: str,
    args: Dict[str, Any],
    allowed_tools: Sequence[str],
    specs: Optional[Dict[str, ToolSpec]],
    text: str,
) -> Action:
    if not tool:
        raise ActionError("missing tool name")
    if tool not in allowed_tools and len(allowed_tools) == 1 and tool in _PLACEHOLDER_TOOLS:
        tool = str(allowed_tools[0])
    if tool not in allowed_tools:
        raise ActionError(f"tool '{tool}' is not allowed here")
    args = dict(args)
    for alias, canonical in _ARG_ALIASES.get(tool, {}).items():
        if alias in args and canonical not in args:
            args[canonical] = args.pop(alias)
    if specs is not None and tool in specs:
        expected = specs[tool].parameters
        required = [name for name, meta in expected.items() if meta.get("required", False)]
        missing = [name for name in required if name not in args]
        if missing and len(required) == 1 and len(args) == 1:
            # Weak models often copy the placeholder "arg"; for single-argument
            # tools the meaning is unambiguous, so accept and rename it.
            only_key = next(iter(args))
            if only_key not in expected:
                args[required[0]] = args.pop(only_key)
                missing = []
        if missing:
            raise ActionError(f"missing arguments for {tool}: {', '.join(missing)}")
    return Action("call", tool=tool, args=args, raw=text)


def _parse_json_action(
    text: str,
    allowed_tools: Sequence[str],
    specs: Optional[Dict[str, ToolSpec]],
) -> Action:
    obj = extract_json_object(text)
    raw_action = str(obj.get("action", "")).strip().lower()
    tool_hint = str(obj.get("tool") or obj.get("name") or obj.get("tool_name") or "").strip()
    normalized_tool = _normalize_tool_name(tool_hint) if tool_hint else _normalize_tool_name(raw_action)
    if raw_action in ("", "call", "tool", "use_tool") or tool_hint:
        kind = "call"
    elif raw_action in ("ask", "clarify", "question"):
        kind = "ask"
    elif raw_action in ("final", "answer", "done", "finish", "respond"):
        kind = "final"
    elif normalized_tool in {_normalize_tool_name(t) for t in allowed_tools}:
        kind = "call"
    else:
        raise ActionError(f"unknown action '{raw_action}'")

    if kind == "call":
        args = obj.get("args", obj.get("arguments", None))
        if args is None:
            reserved = {"action", "tool", "name", "tool_name", "arguments", "args"}
            args = {k: v for k, v in obj.items() if k not in reserved}
        if not isinstance(args, dict):
            raise ActionError("args must be a JSON object")
        args = {k: v for k, v in args.items() if str(k).lower() not in _PLACEHOLDER_PARAMS}
        return _validate_call(normalized_tool, args, allowed_tools, specs, text)
    if kind == "ask":
        question = str(obj.get("question") or obj.get("text") or "").strip()
        if not question:
            raise ActionError("empty ask question")
        return Action("ask", question=question, raw=text)
    text_value = obj.get("text")
    return Action("final", text=str(text_value).strip() if text_value else None, raw=text)


def _parse_xml_action(
    text: str,
    allowed_tools: Sequence[str],
    specs: Optional[Dict[str, ToolSpec]],
) -> Action:
    match = _XML_CALL_RE.search(text)
    if match is None:
        raise ActionError("no <tool_call> block found")
    body = match.group(1)
    func_match = _XML_FUNC_RE.search(body)
    if func_match is None:
        raise ActionError("missing <function=...> block")
    tool = _normalize_tool_name(func_match.group(1))
    args: Dict[str, Any] = {}
    after_func = body[func_match.end():]
    for param in _XML_PARAM_RE.finditer(after_func):
        name = param.group(1).strip()
        value = param.group(2).strip()
        if name.lower() in _PLACEHOLDER_PARAMS:
            continue
        args[name] = value
    return _validate_call(tool, args, allowed_tools, specs, text)


def parse_action(
    text: str,
    allowed_tools: Sequence[str],
    specs: Optional[Dict[str, ToolSpec]] = None,
    fmt: str = "json",
) -> Action:
    if str(fmt).lower() == "xml":
        return _parse_xml_action(text, allowed_tools, specs)
    return _parse_json_action(text, allowed_tools, specs)

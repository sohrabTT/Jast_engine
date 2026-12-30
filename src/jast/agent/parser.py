"""JSON action parser and validator for weak local models."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Sequence

from .schema import Action, ActionError, ToolSpec

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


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
    "time": "get_time",
    "clock": "get_time",
    "date": "get_time",
    "now": "get_time",
    "write": "write_note",
    "save": "write_note",
    "save_note": "write_note",
    "note": "write_note",
}
_ARG_ALIASES = {
    "calculator": {"expr": "expression", "formula": "expression"},
    "read_file": {"file": "path", "filename": "path"},
    "search_files": {"q": "query", "text": "query", "folder": "path"},
    "write_note": {"file": "path", "filename": "path", "text": "content"},
}


def _normalize_tool_name(name: str) -> str:
    key = name.strip().lower()
    return _TOOL_ALIASES.get(key, key)


def parse_action(
    text: str,
    allowed_tools: Sequence[str],
    specs: Optional[Dict[str, ToolSpec]] = None,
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
        tool = normalized_tool
        if not tool:
            raise ActionError("missing tool name")
        if tool not in allowed_tools:
            raise ActionError(f"tool '{tool}' is not allowed here")
        args = obj.get("args", obj.get("arguments", None))
        if args is None:
            reserved = {"action", "tool", "name", "tool_name", "arguments", "args"}
            args = {k: v for k, v in obj.items() if k not in reserved}
        if not isinstance(args, dict):
            raise ActionError("args must be a JSON object")
        args = dict(args)
        for alias, canonical in _ARG_ALIASES.get(tool, {}).items():
            if alias in args and canonical not in args:
                args[canonical] = args.pop(alias)
        if specs is not None and tool in specs:
            expected = specs[tool].parameters
            missing = [name for name in expected if name not in args and expected[name].get("required", False)]
            if missing:
                raise ActionError(f"missing arguments for {tool}: {', '.join(missing)}")
        return Action("call", tool=tool, args=args, raw=text)
    if kind == "ask":
        question = str(obj.get("question") or obj.get("text") or "").strip()
        if not question:
            raise ActionError("empty ask question")
        return Action("ask", question=question, raw=text)
    if kind == "final":
        return Action("final", raw=text)
    raise ActionError(f"unknown action '{raw_action}'")

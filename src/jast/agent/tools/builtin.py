"""Built-in safe tools for the local laptop agent."""

from __future__ import annotations

import ast
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..schema import ToolResult, ToolSpec

_WORKSPACE_DEFAULT = Path(__file__).resolve().parents[4] / "data" / "workspace"
_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"}
_MAX_READ_BYTES = 262_144
_MAX_READ_CHARS = 6000
_MAX_SEARCH_FILES = 500
_MAX_SEARCH_BYTES = 524_288
_MAX_SEARCH_HITS = 20
_MAX_WRITE_CHARS = 20_000


@dataclass
class ToolContext:
    workspace_root: Path
    allow_write: bool = False

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)


def _resolve_path(ctx: ToolContext, raw: str, must_exist: bool = False) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError("invalid path")
    candidate = Path(raw.strip())
    root = ctx.workspace_root
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("path is outside the workspace")
    if must_exist and not resolved.is_file():
        raise ValueError("file not found")
    return resolved


def _read_text_file(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    try:
        path = _resolve_path(ctx, str(args.get("path", "")), must_exist=True)
    except ValueError as exc:
        return ToolResult(False, error=str(exc))
    try:
        data = path.read_bytes()
        truncated_bytes = len(data) > _MAX_READ_BYTES
        text = data[:_MAX_READ_BYTES].decode("utf-8", errors="replace")
    except OSError as exc:
        return ToolResult(False, error=f"read failed: {exc}")
    if "\x00" in text[:2000]:
        return ToolResult(False, error="binary file is not supported")
    truncated_chars = len(text) > _MAX_READ_CHARS
    if truncated_chars:
        text = text[:_MAX_READ_CHARS]
    rel = path.relative_to(ctx.workspace_root).as_posix()
    note = "\n...[truncated]" if (truncated_bytes or truncated_chars) else ""
    return ToolResult(True, content=f"{rel}\n{text}{note}")


def _search_files(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    query = str(args.get("query", "")).strip()
    if not query:
        return ToolResult(False, error="query is required")
    raw_path = str(args.get("path", ".") or ".")
    try:
        base = _resolve_path(ctx, raw_path, must_exist=False)
    except ValueError as exc:
        return ToolResult(False, error=str(exc))
    if not base.exists():
        return ToolResult(False, error="search path not found")
    needle = query.lower()
    hits: List[str] = []
    scanned = 0
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            if scanned >= _MAX_SEARCH_FILES or len(hits) >= _MAX_SEARCH_HITS:
                break
            path = Path(root) / fname
            try:
                if path.stat().st_size > _MAX_SEARCH_BYTES:
                    continue
                data = path.read_bytes()
                if b"\x00" in data[:2000]:
                    continue
                text = data.decode("utf-8", errors="replace")
            except OSError:
                continue
            scanned += 1
            rel = path.relative_to(ctx.workspace_root).as_posix()
            for lineno, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    snippet = line.strip()[:200]
                    hits.append(f"{rel}:{lineno}: {snippet}")
                    if len(hits) >= _MAX_SEARCH_HITS:
                        break
            if len(hits) >= _MAX_SEARCH_HITS:
                break
        if scanned >= _MAX_SEARCH_FILES or len(hits) >= _MAX_SEARCH_HITS:
            break
    if not hits:
        return ToolResult(True, content=f"no matches for {query!r} ({scanned} files scanned)")
    return ToolResult(True, content="\n".join(hits))


def _write_note(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    if not ctx.allow_write:
        return ToolResult(False, error="write permission is required")
    raw_path = str(args.get("path", "")).strip()
    content = str(args.get("content", ""))
    if not raw_path:
        return ToolResult(False, error="path is required")
    if len(content) > _MAX_WRITE_CHARS:
        return ToolResult(False, error=f"content too large (max {_MAX_WRITE_CHARS} chars)")
    suffix = Path(raw_path).suffix.lower()
    if suffix and suffix not in {".md", ".txt", ".json", ".csv", ".log"}:
        return ToolResult(False, error="unsupported note file extension")
    try:
        path = _resolve_path(ctx, raw_path, must_exist=False)
    except ValueError as exc:
        return ToolResult(False, error=str(exc))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, error=f"write failed: {exc}")
    return ToolResult(True, content=f"wrote {path.relative_to(ctx.workspace_root).as_posix()} ({len(content)} chars)")


_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Tuple,
    ast.List,
)


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if abs(right) > 100:
            raise ValueError("exponent too large")
        return left ** right
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(el) for el in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in _FUNCS or node.keywords:
            raise ValueError("function not allowed")
        args = [_eval_node(a) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise ValueError("unsupported expression")


_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _calculator(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    expr = str(args.get("expression", "")).strip()
    if not expr or len(expr) > 240:
        return ToolResult(False, error="expression is empty or too long")
    cleaned = expr.translate(_DIGIT_TRANS).replace("×", "*").replace("÷", "/").replace("^", "**")
    try:
        tree = ast.parse(cleaned, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ValueError(f"unsupported syntax: {type(node).__name__}")
        value = _eval_node(tree)
        if isinstance(value, float):
            if math.isfinite(value) and abs(value - round(value)) < 1e-12:
                value = int(round(value))
            else:
                value = round(value, 10)
        return ToolResult(True, content=f"{expr} = {value}")
    except Exception as exc:
        return ToolResult(False, error=f"invalid expression: {exc}")


def _get_time(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    now = datetime.now().astimezone()
    return ToolResult(True, content=now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)"))


DEFAULT_TOOL_SPECS: Dict[str, ToolSpec] = {
    "calculator": ToolSpec(
        "calculator", "math expression",
        {"expression": {"required": True}},
    ),
    "read_file": ToolSpec(
        "read_file", "read workspace text file",
        {"path": {"required": True}},
    ),
    "search_files": ToolSpec(
        "search_files", "search text in workspace files",
        {"query": {"required": True}, "path": {"required": False}},
    ),
    "get_time": ToolSpec(
        "get_time", "current local date and time",
        {},
    ),
    "write_note": ToolSpec(
        "write_note", "save a text note in workspace",
        {"path": {"required": True}, "content": {"required": True}},
    ),
}


def build_tool_handlers() -> Dict[str, Any]:
    return {
        "calculator": _calculator,
        "read_file": _read_text_file,
        "search_files": _search_files,
        "get_time": _get_time,
        "write_note": _write_note,
    }


def run_tool(name: str, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
    handlers = build_tool_handlers()
    handler = handlers.get(name)
    if handler is None:
        return ToolResult(False, error=f"unknown tool: {name}")
    try:
        return handler(ctx, args or {})
    except Exception as exc:
        return ToolResult(False, error=f"{type(exc).__name__}: {exc}")

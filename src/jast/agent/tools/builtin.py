"""Built-in safe tools for the local laptop agent."""

from __future__ import annotations

import ast
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote_plus, urlparse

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


def _format_bytes(value: int) -> str:
    return f"{value / (1024 ** 3):.2f} GB"


def _normalize_drive_path(raw: str) -> str:
    text = raw.strip().strip("\"'")
    if os.name != "nt":
        return text or "/"
    patterns = (
        r"(?i)(?:^|[^a-z])([a-z])\s*(?::|\\|/\s|drive\b|disk\b)",
        r"(?i)(?:drive|disk|درایو|دیسک)\s*([a-z])\b",
        r"(?i)^([a-z])$",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper() + ":\\"
    return text


def _disk_usage(raw_path: str) -> ToolResult:
    raw = raw_path.strip().strip("\"'")
    if not raw:
        if os.name == "nt":
            raw = (os.environ.get("SystemDrive") or "C:") + "\\"
        else:
            raw = "/"
    target = Path(raw)
    if not target.exists() and os.name == "nt":
        target = Path(_normalize_drive_path(raw))
    if not target.exists():
        return ToolResult(False, error=f"path not found: {raw}")
    try:
        usage = shutil.disk_usage(target)
        if usage.total <= 0:
            return ToolResult(False, error="disk usage unavailable")
    except OSError as exc:
        return ToolResult(False, error=f"disk usage failed: {exc}")
    percent_free = 100.0 * usage.free / usage.total
    label = str(target)
    if os.name == "nt":
        drive, _ = os.path.splitdrive(str(target.resolve()))
        label = (drive.rstrip(":\\/") if drive else label.rstrip("\\/")) + ":"
    return ToolResult(
        True,
        content=(
            f"{label} total {_format_bytes(usage.total)}, used {_format_bytes(usage.used)}, "
            f"free {_format_bytes(usage.free)} ({percent_free:.1f}% free)"
        ),
    )


def _memory_info() -> Optional[tuple]:
    try:
        if os.name == "nt":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            total = int(status.ullTotalPhys)
            available = int(status.ullAvailPhys)
            return total, total - available, available
        with open("/proc/meminfo", encoding="utf-8") as fh:
            values: Dict[str, int] = {}
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    values[key] = int(parts[0]) * 1024
        total = values.get("MemTotal")
        available = values.get("MemAvailable", values.get("MemFree"))
        if total and available:
            return total, total - available, available
    except Exception:
        return None
    return None


def _system_info(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    query = str(args.get("query", "") or "").strip()
    raw_path = str(args.get("path", "") or "").strip()
    combined = " ".join(part for part in (query, raw_path) if part).strip()
    low = combined.lower()
    if not low:
        return ToolResult(False, error="query is required (time, disk, memory, cpu, os)")
    if re.search(r"(disk|drive|space|storage|درایو|دیسک|فضا|هارد|حجم|[a-z]:)", low) or re.fullmatch(r"[a-z]", low):
        target_arg = raw_path
        if not target_arg and (
            re.search(r"[a-z]:|[\\/]", query)
            or re.search(r"(?:drive|disk|درایو|دیسک)\s*[a-z]\b", query, re.I)
            or re.fullmatch(r"[a-zA-Z]", query.strip())
        ):
            target_arg = query
        return _disk_usage(target_arg)
    if re.search(r"(time|date|clock|ساعت|زمان|تاریخ|روز)", low):
        now = datetime.now().astimezone()
        return ToolResult(True, content=now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)"))
    if re.search(r"(memory|ram|حافظه|رم)", low):
        memory = _memory_info()
        if memory is None:
            return ToolResult(False, error="memory usage unavailable")
        total, used, free = memory
        return ToolResult(
            True,
            content=(
                f"RAM total {_format_bytes(total)}, used {_format_bytes(used)}, "
                f"free {_format_bytes(free)} ({100.0 * free / total:.1f}% free)"
            ),
        )
    if re.search(r"(cpu|processor|پردازنده)", low):
        cores = os.cpu_count() or 0
        name = platform.processor() or platform.machine() or "unknown"
        return ToolResult(True, content=f"CPU: {cores} logical cores, {name}")
    if re.search(r"(os|system|platform|سیستم\s*عامل|ویندوز|لینوکس|مک)", low):
        return ToolResult(
            True,
            content=f"{platform.system()} {platform.release()} ({platform.machine()})",
        )
    return ToolResult(False, error=f"unsupported query: {combined}; use time, disk, memory, cpu, os")


def _find_chrome() -> Optional[str]:
    env_path = os.environ.get("CHROME_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chrome")


def _launch_browser(url: str, browser: str = "") -> str:
    wanted = browser.strip().lower()
    if wanted in ("", "chrome", "google chrome", "کروم"):
        chrome = _find_chrome()
        if chrome:
            flags = 0
            if os.name == "nt":
                flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(
                [chrome, url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            return "Google Chrome"
        if wanted:
            raise RuntimeError("Google Chrome not found")
    if not webbrowser.open(url):
        raise RuntimeError("could not open the default browser")
    return "default browser"


def _build_open_url(args: Dict[str, Any]) -> str:
    raw_url = str(args.get("url", "") or "").strip().strip("\"'")
    if raw_url:
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", raw_url):
            raw_url = "https://" + raw_url
        parsed = urlparse(raw_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError("only http/https URLs are allowed")
        return raw_url
    query = str(args.get("query", "") or "").strip()
    site = str(args.get("site", "") or "").strip().lower()
    combined = f"{site} {query}".lower()
    query_clean = re.sub(r"(?i)\b(?:youtube|google)\b", "", query).strip()
    query_clean = re.sub(r"[\u0600-\u06FF]*(?:یوتیوب|گوگل)[\u0600-\u06FF]*", "", query_clean).strip()
    if "youtube" in combined or "یوتیوب" in combined:
        if not query_clean:
            return "https://www.youtube.com/"
        return "https://www.youtube.com/results?search_query=" + quote_plus(query_clean)
    if "google" in combined or "گوگل" in combined:
        if not query_clean:
            return "https://www.google.com/"
        return "https://www.google.com/search?q=" + quote_plus(query_clean)
    if query_clean:
        return "https://www.google.com/search?q=" + quote_plus(query_clean)
    return "https://www.google.com/"


_QUERY_STOP_EN = {
    "hey", "hi", "hello", "please", "can", "could", "you", "u", "me", "for", "and", "or",
    "open", "launch", "start", "search", "look", "up", "find", "get", "put", "show", "play",
    "watch", "browse", "go", "to", "on", "in", "a", "an", "the", "some", "this", "that",
    "google", "chrome", "youtube", "video", "videos", "clip", "website", "web", "internet",
    "thanks", "thank", "how", "are",
}
_QUERY_STOP_FA = {
    "سلام", "چطوری", "خوبی", "مرسی", "ممنون", "لطفا", "لطفاً", "یوتیوب", "گوگل", "کروم", "مرورگر",
    "رو", "را", "باز", "بازکن", "کن", "برام", "برای", "من", "یه", "یک", "بزار", "بذار", "بگذار",
    "پخش", "پلی", "بیار", "بده", "نشون", "جستجو", "سرچ", "پیدا", "در", "توی", "از", "به",
    "میخوام", "می", "خوام", "صفحه", "سایت", "وب", "عبارت", "واژه", "کلمه", "لطفا", "بعد",
    "هم", "اون", "این", "اگه", "اگر", "میشه", "میتونی", "میتونم", "ببینم", "برات", "بکن",
}


def _extract_search_query(text: str) -> str:
    normalized = text.replace("ي", "ی").replace("ك", "ک").replace("‌", " ")
    tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    kept: List[str] = []
    for token in tokens:
        low = token.lower()
        if low in _QUERY_STOP_EN or token in _QUERY_STOP_FA:
            continue
        if len(token) <= 1:
            continue
        kept.append(token)
    return " ".join(kept).strip()


_WEB_APPS = {
    "telegram": "https://web.telegram.org/",
    "تلگرام": "https://web.telegram.org/",
    "whatsapp": "https://web.whatsapp.com/",
    "واتساپ": "https://web.whatsapp.com/",
    "واتس‌اپ": "https://web.whatsapp.com/",
    "discord": "https://discord.com/app",
    "دیسکورد": "https://discord.com/app",
    "instagram": "https://www.instagram.com/",
    "اینستاگرام": "https://www.instagram.com/",
    "spotify": "https://open.spotify.com/",
    "اسپاتیفای": "https://open.spotify.com/",
    "gmail": "https://mail.google.com/",
    "جیمیل": "https://mail.google.com/",
    "x": "https://x.com/",
    "twitter": "https://x.com/",
    "توییتر": "https://x.com/",
    "linkedin": "https://www.linkedin.com/",
    "لینکدین": "https://www.linkedin.com/",
    "slack": "https://app.slack.com/",
    "اسلک": "https://app.slack.com/",
}


def derive_open_args(messages: Any) -> Optional[Dict[str, Any]]:
    user_texts: List[str] = []
    for message in messages or []:
        if isinstance(message, dict) and str(message.get("role", "")) == "user":
            content = str(message.get("content", "")).strip()
            if content:
                user_texts.append(content)
    if not user_texts:
        return None
    text = user_texts[-1]
    history = " ".join(user_texts[-4:-1])
    url_match = re.search(r"https?://[^\s<>\"']+", text)
    if url_match:
        return {"url": url_match.group(0).rstrip(".,;)]}")}
    domain_match = re.search(
        r"\b((?:www\.)?[a-z0-9-]+\.(?:com|org|net|io|dev|ai)(?:/[^\s<>\"']*)?)",
        text,
        re.I,
    )
    if domain_match and not re.search(r"(?i)youtube|یوتیوب|google|گوگل", text):
        return {"url": "https://" + domain_match.group(1).rstrip(".,;)]}")}
    browser_mention = bool(re.search(r"(?i)chrome|browser|کروم|مرورگر", text))
    open_intent = bool(re.search(r"(?i)\b(?:open|launch|start|show)\b|باز\s*کن|بازش\s*کن|اجرا\s*کن|باز", text))
    if browser_mention and open_intent:
        normalized_text = text.lower().replace("ي", "ی").replace("ك", "ک").replace("‌", " ")
        for name, app_url in _WEB_APPS.items():
            key = name.lower().replace("‌", " ")
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(key) + r"(?![A-Za-z0-9])", normalized_text):
                return {"url": app_url}
        query = _extract_search_query(text)
        if query:
            return {"site": "google", "query": query}
        return {}
    site = ""
    if re.search(r"(?i)youtube|یوتیوب", text):
        site = "youtube"
    elif re.search(r"(?i)google|گوگل", text):
        site = "google"
    media_request = bool(
        re.search(
            r"(?i)\b(?:play|put|show|find|get|watch)\b.*\b(?:vlog|video|clip|song|music|movie)\b"
            r"|(?:ولاگ|ولگ|ویدیو|ویدئو|کلیپ|آهنگ|موسیقی|فیلم).*(?:بزار|بذار|بگذار|پخش|پلی|بیار)"
            r"|(?:بزار|بذار|بگذار|پخش\s*کن|بیار).*(?:ولاگ|ولگ|ویدیو|ویدئو|کلیپ|آهنگ|موسیقی|فیلم)",
            text,
        )
    )
    if not site and media_request and re.search(r"(?i)youtube|یوتیوب", history):
        site = "youtube"
    browser_request = bool(
        site
        or media_request
        or re.search(
            r"(?i)\b(?:open|launch|start|search|look up|browse|visit)\b.*\b(?:chrome|browser|website|webpage|url|link|[a-z0-9-]+\.(?:com|org|net|io|dev|ai))\b"
            r"|باز\s*کن|جست\s*و?\s*جو|سرچ",
            text,
        )
    )
    if not browser_request:
        return None
    query = _extract_search_query(text)
    if site == "youtube" and query in ("ولاگ", "ولگ"):
        query = ""
    args: Dict[str, Any] = {}
    if site:
        args["site"] = site
    if query:
        args["query"] = query
    return args


def _open_url(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    try:
        url = _build_open_url(args)
    except ValueError as exc:
        return ToolResult(False, error=str(exc))
    browser = str(args.get("browser", "") or "").strip()
    try:
        label = _launch_browser(url, browser)
    except Exception as exc:
        return ToolResult(False, error=f"open browser failed: {exc}")
    return ToolResult(True, content=f"opened {url} in {label}")


def _windows_launch(path: str) -> None:
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)


def _find_app_path_registry(name: str) -> Optional[str]:
    if os.name != "nt":
        return None
    try:
        import winreg
    except Exception:
        return None
    candidates = [name]
    if not name.lower().endswith(".exe"):
        candidates.append(name + ".exe")
    roots = (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE)
    for root in roots:
        for candidate in candidates:
            key_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths" + "\\" + candidate
            try:
                with winreg.OpenKey(root, key_path) as key:
                    value, _kind = winreg.QueryValueEx(key, "")
                    resolved = str(value).strip().strip('"')
                    if resolved and Path(resolved).is_file():
                        return resolved
            except OSError:
                continue
    return None


def _find_start_menu_app(name: str) -> Optional[str]:
    if os.name != "nt":
        return None
    wanted = name.strip().strip('"').lower()
    if wanted.lower().endswith(".exe"):
        wanted = wanted[:-4]
    if not wanted:
        return None
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("ProgramData", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    exact: List[Path] = []
    loose: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() not in (".lnk", ".exe", ".url", ".appref-ms"):
                continue
            stem = path.stem.strip().lower()
            if stem == wanted:
                exact.append(path)
            elif wanted in stem or stem in wanted:
                loose.append(path)
    matches = exact or loose
    if not matches:
        return None
    matches.sort(key=lambda p: (len(p.stem), len(str(p))))
    return str(matches[0])


def _resolve_chrome_or_app(raw: str) -> str:
    text = raw.strip().strip("\"'")
    if not text:
        raise ValueError("app is required")
    low = text.lower()
    aliases = {
        "chrome": "chrome",
        "google chrome": "chrome",
        "کروم": "chrome",
        "notepad": "notepad.exe",
        "note pad": "notepad.exe",
        "نت پد": "notepad.exe",
        "نت‌پد": "notepad.exe",
        "calculator": "calc.exe",
        "calc": "calc.exe",
        "ماشین حساب": "calc.exe",
        "ماشین‌حساب": "calc.exe",
        "paint": "mspaint.exe",
        "نقاشی": "mspaint.exe",
        "explorer": "explorer.exe",
        "file manager": "explorer.exe",
        "files": "explorer.exe",
        "فایل منیجر": "explorer.exe",
        "cmd": "cmd.exe",
        "command prompt": "cmd.exe",
        "terminal": "wt.exe",
        "powershell": "powershell.exe",
        "task manager": "taskmgr.exe",
        "مدیر وظایف": "taskmgr.exe",
        "settings": "ms-settings:",
        "تنظیمات": "ms-settings:",
        "edge": "msedge.exe",
        "firefox": "firefox.exe",
        "vlc": "vlc.exe",
        "spotify": "spotify.exe",
        "word": "winword.exe",
        "excel": "excel.exe",
    }
    aliases.update({
        "telegram": "telegram.exe",
        "whatsapp": "whatsapp.exe",
        "discord": "discord.exe",
        "slack": "slack.exe",
        "signal": "signal.exe",
        "teams": "ms-teams.exe",
        "skype": "skype.exe",
        "zoom": "zoom.exe",
        "obs": "obs64.exe",
        "vscode": "code.exe",
        "vs code": "code.exe",
        "steam": "steam.exe",
    })
    target = aliases.get(low, text)
    if target == "chrome":
        chrome = _find_chrome()
        if not chrome:
            raise RuntimeError("Google Chrome not found")
        _windows_launch(chrome)
        return "Google Chrome"
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
        if os.name != "nt":
            raise RuntimeError("protocol launch is Windows-only")
        os.startfile(target)
        label = "Settings" if target.startswith("ms-settings:") else target
        return label
    candidate = Path(target)
    if candidate.is_file():
        os.startfile(str(candidate))
        return candidate.name
    executable = shutil.which(target)
    if not executable and not target.lower().endswith(".exe"):
        executable = shutil.which(target + ".exe")
    if not executable:
        executable = _find_app_path_registry(target)
    if executable:
        _windows_launch(executable)
        return Path(executable).name
    shortcut = _find_start_menu_app(target)
    if shortcut:
        os.startfile(shortcut)
        return Path(shortcut).stem
    if os.name == "nt":
        try:
            os.startfile(target)
            return target
        except OSError as exc:
            raise RuntimeError(f"app not found: {text}") from exc
    raise RuntimeError(f"app not found: {text}")


def _desktop_pyautogui():
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    return pyautogui


def _focus_window(title: str) -> None:
    if not title.strip():
        return
    import uiautomation as auto

    auto.SetGlobalSearchTimeout(2)
    win = auto.WindowControl(searchDepth=1, SubName=title.strip())
    if not win.Exists(2):
        raise ValueError(f"window not found: {title}")
    try:
        win.SetFocus()
    except Exception:
        win.Click()


def _list_windows() -> List[str]:
    import uiautomation as auto

    auto.SetGlobalSearchTimeout(2)
    titles: List[str] = []
    for child in auto.GetRootControl().GetChildren():
        try:
            if child.ControlTypeName == "WindowControl" and child.Name.strip():
                titles.append(child.Name.strip())
        except Exception:
            continue
    return titles[:30]


def _click_control(text: str, window: str, clicks: int, button: str) -> str:
    import uiautomation as auto

    auto.SetGlobalSearchTimeout(2)
    if window.strip():
        _focus_window(window)
        win = auto.WindowControl(searchDepth=1, SubName=window.strip())
        root = win
    else:
        root = auto.GetForegroundControl() or auto.GetRootControl()
    control = None
    for control_cls in (
        auto.ButtonControl,
        auto.HyperlinkControl,
        auto.MenuItemControl,
        auto.CheckBoxControl,
        auto.ListItemControl,
        auto.TabItemControl,
        auto.TextControl,
    ):
        candidate = control_cls(searchFromControl=root, SubName=text, searchDepth=12)
        if candidate.Exists(1):
            control = candidate
            break
    if control is None:
        candidate = auto.Control(searchFromControl=root, SubName=text, searchDepth=12)
        if candidate.Exists(1):
            control = candidate
    if control is None:
        raise ValueError(f"control not found: {text}")
    pyautogui = _desktop_pyautogui()
    try:
        rect = control.BoundingRectangle
        x = int((rect.left + rect.right) // 2)
        y = int((rect.top + rect.bottom) // 2)
        pyautogui.click(x, y, clicks=clicks, interval=0.15, button=button)
    except Exception:
        control.Click()
    return f"clicked '{text}'"

def _type_text(text: str) -> None:
    pyautogui = _desktop_pyautogui()
    if text.isascii():
        pyautogui.write(text, interval=0.02)
        return
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        pyautogui.hotkey("ctrl", "v")
        root.update()
        root.destroy()
    except Exception:
        pyautogui.write(text, interval=0.02)


def _desktop_type(text: str, window: str) -> str:
    _focus_window(window)
    _type_text(text)
    return f"typed {len(text)} chars"


def _wait_for_window(keyword: str, timeout: float = 8.0) -> str:
    wanted = keyword.strip().strip('"').lower()
    if wanted.endswith(".exe"):
        wanted = wanted[:-4]
    if not wanted:
        return ""
    deadline = time.monotonic() + max(0.2, min(timeout, 30.0))
    while time.monotonic() < deadline:
        try:
            titles = _list_windows()
        except Exception:
            titles = []
        exact = [title for title in titles if title.strip().lower() == wanted]
        partial = [title for title in titles if wanted in title.lower()]
        found = (exact or partial)
        if found:
            title = found[0]
            _focus_window(title)
            return title
        time.sleep(0.4)
    return ""


def _desktop_send_message(
    app: str,
    contact: str,
    message: str,
    window: str,
    send: bool,
    search_keys: str,
    timeout: float,
) -> str:
    label = ""
    if app.strip():
        label = _resolve_chrome_or_app(app)
        time.sleep(0.8)
    target = (window or label or app).strip().strip('"')
    title = _wait_for_window(target, timeout) if target else ""
    if target and not title:
        raise ValueError(f"window not found for {target!r}")
    pyautogui = _desktop_pyautogui()
    if contact.strip():
        parts = [part.strip().lower() for part in re.split(r"\s*\+\s*", search_keys or "ctrl+f") if part.strip()]
        if len(parts) > 1:
            pyautogui.hotkey(*parts)
        elif parts:
            pyautogui.press(parts[0])
        time.sleep(0.4)
        _type_text(contact.strip())
        time.sleep(0.6)
        pyautogui.press("enter")
        time.sleep(0.7)
    where = title or "active window"
    if not message:
        return f"opened chat with {contact or 'contact'} in {where} (no message sent)"
    _type_text(message)
    time.sleep(0.2)
    if send:
        pyautogui.press("enter")
    return (
        f"sent message to {contact or 'contact'} in {label or where}"
        if send
        else f"typed message to {contact or 'contact'} in {label or where} (not sent)"
    )


_KEY_ALIASES = {
    "return": "enter",
    "escape": "esc",
    "play_pause": "playpause",
    "play/pause": "playpause",
    "playpause": "playpause",
    "next": "nexttrack",
    "next_track": "nexttrack",
    "nexttrack": "nexttrack",
    "prev": "prevtrack",
    "previous": "prevtrack",
    "prev_track": "prevtrack",
    "prevtrack": "prevtrack",
    "volume_up": "volumeup",
    "volume_down": "volumedown",
    "volume_mute": "volumemute",
    "mute": "volumemute",
}


def _desktop_key(keys: str, window: str) -> str:
    _focus_window(window)
    pyautogui = _desktop_pyautogui()
    parts = [part.strip().lower() for part in re.split(r"\s*\+\s*", keys) if part.strip()]
    if not parts:
        raise ValueError("keys are required")
    parts = [_KEY_ALIASES.get(part, part) for part in parts]
    if len(parts) == 1:
        pyautogui.press(parts[0])
    else:
        pyautogui.hotkey(*parts)
    return "pressed " + "+".join(parts)


def _desktop(ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    action = str(args.get("action", "") or "").strip().lower()
    action = {
        "open": "open_app",
        "launch": "open_app",
        "start": "open_app",
        "tap": "click",
        "press_button": "click",
        "write": "type",
        "enter_text": "type",
        "hotkey": "key",
        "press": "key",
        "keys": "key",
        "play": "media",
        "pause": "media",
        "play_pause": "media",
        "windows": "list_windows",
        "list": "list_windows",
        "activate": "focus",
        "send": "send_message",
        "message": "send_message",
        "dm": "send_message",
        "wait": "wait",
        "sleep": "wait",
        "pause_wait": "wait",
        "sequence": "sequence",
        "batch": "sequence",
        "run_steps": "sequence",
        "steps": "sequence",
    }.get(action, action)
    window = str(args.get("window", "") or "").strip()
    try:
        if action == "open_app":
            raw_app = str(args.get("app", "") or args.get("name", "") or args.get("text", "") or "").strip()
            label = _resolve_chrome_or_app(raw_app)
            return ToolResult(True, content=f"opened {label}")
        if action == "list_windows":
            titles = _list_windows()
            if not titles:
                return ToolResult(True, content="no visible windows")
            return ToolResult(True, content="\n".join(titles))
        if action == "focus":
            title = window or str(args.get("text", "") or args.get("app", "") or "").strip()
            _focus_window(title)
            return ToolResult(True, content=f"focused window: {title}")
        if action == "click":
            text = str(args.get("text", "") or "").strip()
            clicks = int(args.get("clicks", 2 if args.get("double") else 1) or 1)
            clicks = max(1, min(clicks, 3))
            button = str(args.get("button", "left") or "left").strip().lower()
            if button not in ("left", "right", "middle"):
                button = "left"
            if args.get("x") is not None and args.get("y") is not None:
                _focus_window(window)
                x, y = int(float(args["x"])), int(float(args["y"]))
                _desktop_pyautogui().click(x, y, clicks=clicks, interval=0.15, button=button)
                return ToolResult(True, content=f"clicked at {x},{y}")
            if not text:
                return ToolResult(False, error="click needs text or x and y")
            message = _click_control(text, window, clicks, button)
            return ToolResult(True, content=message)
        if action == "type":
            text = str(args.get("text", "") or "")
            if not text:
                return ToolResult(False, error="text is required")
            message = _desktop_type(text, window)
            return ToolResult(True, content=message)
        if action == "key":
            keys = str(args.get("keys", "") or args.get("key", "") or args.get("text", "") or "").strip()
            if not keys:
                return ToolResult(False, error="keys are required")
            message = _desktop_key(keys, window)
            return ToolResult(True, content=message)
        if action == "media":
            media_key = str(
                args.get("keys", "") or args.get("key", "") or args.get("media", "") or args.get("text", "") or "play_pause"
            ).strip()
            message = _desktop_key(_KEY_ALIASES.get(media_key.lower(), media_key), window)
            return ToolResult(True, content=message)
        if action == "scroll":
            _focus_window(window)
            amount = int(float(args.get("amount", -500) or -500))
            _desktop_pyautogui().scroll(amount)
            return ToolResult(True, content=f"scrolled {amount}")
        if action == "wait":
            seconds = float(args.get("seconds", args.get("amount", 1.0)) or 1.0)
            seconds = max(0.0, min(seconds, 30.0))
            time.sleep(seconds)
            return ToolResult(True, content=f"waited {seconds:g}s")
        if action == "send_message":
            app = str(args.get("app", "") or "").strip()
            contact = str(args.get("contact", args.get("to", args.get("person", args.get("recipient", "")))) or "").strip()
            message = str(args.get("text", args.get("message", "")) or "")
            send = args.get("send", True)
            if isinstance(send, str):
                send = send.strip().lower() not in ("false", "0", "no", "off")
            search_keys = str(args.get("search_keys", args.get("keys", "") or "ctrl+f").strip() or "ctrl+f")
            timeout = float(args.get("timeout", 8.0) or 8.0)
            if not app and not window:
                if not contact:
                    return ToolResult(False, error="send_message needs app or window (or contact for active window)")
            message_text = _desktop_send_message(app, contact, message, window, bool(send), search_keys, timeout)
            return ToolResult(True, content=message_text)
        if action == "sequence":
            raw_steps = args.get("steps", args.get("actions", ""))
            if isinstance(raw_steps, str):
                try:
                    raw_steps = json.loads(raw_steps)
                except Exception as exc:
                    return ToolResult(False, error=f"steps must be a JSON array: {exc}")
            if not isinstance(raw_steps, list) or not raw_steps:
                return ToolResult(False, error="steps must be a non-empty JSON array")
            if len(raw_steps) > 12:
                return ToolResult(False, error="too many steps (max 12)")
            results: List[str] = []
            for index, step_args in enumerate(raw_steps, 1):
                if not isinstance(step_args, dict):
                    return ToolResult(False, error=f"step {index} must be an object")
                step_result = _desktop(ctx, step_args)
                if not step_result.ok:
                    return ToolResult(False, error=f"step {index} failed: {step_result.error}")
                results.append(f"{index}: {step_result.content}")
            return ToolResult(True, content="; ".join(results))
    except Exception as exc:
        return ToolResult(False, error=f"desktop {action or 'action'} failed: {exc}")
    return ToolResult(
        False,
        error=(
            f"unsupported desktop action: {action or 'missing'}; use open_app, click, type, key, media, "
            "list_windows, focus, scroll, wait, send_message, sequence"
        ),
    )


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
    "system_info": ToolSpec(
        "system_info", "local system info; query time|disk|memory|cpu|os (optional path for disk)",
        {"query": {"required": True}, "path": {"required": False}},
    ),
    "open_url": ToolSpec(
        "open_url", "open any URL or search the web in any browser (site/query or url)",
        {"url": {"required": False}, "query": {"required": False}, "site": {"required": False}, "browser": {"required": False}},
    ),
    "desktop": ToolSpec(
        "desktop",
        "control ANY desktop app: open_app(app), click(text or x,y), type(text), key(keys like ctrl+l or enter), "
        "media(keys), list_windows, focus(window), scroll(amount), wait(seconds), "
        "send_message(app,contact,text) opens the app/chat and sends a message, "
        "sequence(steps) runs a JSON array of desktop action objects in order",
        {
            "action": {"required": True},
            "app": {"required": False},
            "text": {"required": False},
            "window": {"required": False},
            "contact": {"required": False},
            "x": {"required": False},
            "y": {"required": False},
            "keys": {"required": False},
            "amount": {"required": False},
            "seconds": {"required": False},
            "steps": {"required": False},
            "send": {"required": False},
        },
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
        "system_info": _system_info,
        "open_url": _open_url,
        "desktop": _desktop,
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

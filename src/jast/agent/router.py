"""Deterministic, dependency-free router for the local agent."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class RouteDecision:
    mode: str  # direct | agent
    intent: str
    tools: Tuple[str, ...] = ()
    confidence: float = 0.0
    reason: str = ""

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["tools"] = list(self.tools)
        return data


_FILE_PATTERNS = (
    r"\b(?:file|files|folder|directory|workspace|read|search|find|grep)\b",
    r"\blist\s+(?:files|folder|directory)\b",
    r"[A-Za-z0-9_./-]+\.(?:md|txt|json|csv|log|py)\b",
    r"(فایل|فایل‌|پوشه|دایرکتوری|بخوان|باز\s*کن|جستجو|جست‌وجو|پیدا\s*کن|بگرد)",
)
_MATH_PATTERNS = (
    r"\b(?:calculate|compute|calculator|evaluate|how much is|what is)\b.*[\d+\-*/^().]",
    r"\d+\s*[\+\-\*/x×÷^]\s*\d+",
    r"(محاسبه|حساب\s*کن|ضربدر|تقسیم\s*بر)",
)
_TIME_PATTERNS = (
    r"\b(?:what time|current time|time is it|today|date|what day)\b",
    r"(ساعت\s*چند|چه\s*ساعتی|تاریخ\s*امروز|چه\s*روزی|امروز\s*چند)",
)
_OPEN_PATTERNS = (
    r"\b(?:open|launch|start)\b.*\b(?:chrome|browser|firefox|edge|youtube|google|website|webpage|url|link)\b",
    r"\b(?:search|look up|find)\b.*\b(?:youtube|google|web|internet|online)\b",
    r"\b(?:go to|visit)\b.*(?:https?://|\b[a-z0-9-]+\.(?:com|org|net|io)\b)",
    r"\b(?:open|launch|start)\b.*\b[a-z0-9-]+\.(?:com|org|net|io|dev|ai)\b",
    r"(?:باز\s*کن|بازش\s*کن|اجرا\s*کن).*(?:کروم|مرورگر|یوتیوب|گوگل|سایت|وب\s*سایت|لینک)",
    r"(?:کروم|مرورگر).*(?:باز\s*کن|بازش\s*کن|اجرا\s*کن)",
    r"(?:باز\s*کن|بازش\s*کن|اجرا\s*کن).*(?:روی|در|توی|با)\s*(?:کروم|مرورگر)",
    r"\b(?:open|launch|start)\b.*\b(?:on|in|with)\s+(?:chrome|browser)\b",
    r"(?:جست\s*و?\s*جو|سرچ).*(?:یوتیوب|گوگل|اینترنت|وب)",
    r"(?:یوتیوب|گوگل).*(?:جست\s*و?\s*جو|سرچ|باز\s*کن)",
    r"(?:ولاگ|ولگ|ویدیو|ویدئو|کلیپ).*(?:بزار|بذار|بگذار|بیار)",
    r"(?:بزار|بذار|بگذار|بیار).*(?:ولاگ|ولگ|ویدیو|ویدئو|کلیپ)",
    r"\b(?:play|put|show|find|get)\b.*\b(?:vlog|youtube)\b",
)
_DESKTOP_PATTERNS = (
    r"\b(?:open|launch|start)\b.*\b(?:app|application|program|notepad|calculator|calc|paint|explorer|file manager|cmd|command prompt|terminal|powershell|vlc|spotify|whatsapp|telegram|word|excel|settings|task manager)\b",
    r"\b(?:click|double[- ]click|tap)\b",
    r"\btype\b.*\b(?:in|into|field|box|notepad|app|window|text)\b",
    r"\bpress\b.*\b(?:key|enter|tab|esc|escape|space|ctrl|alt|shift|play|pause)\b",
    r"\b(?:play|pause|resume|next|previous|mute|volume)\b.*\b(?:video|music|song|media|track|movie|audio)\b",
    r"\b(?:scroll|media)\b",
    r"(?:باز\s*کن|اجرا\s*کن).*(?:برنامه|اپلیکیشن|نت\s*پد|ماشین\s*حساب|ماشین‌حساب|نقاشی|فایل\s*منیجر|تنظیمات|مدیر\s*وظایف|اسپاتیفای|واتساپ|تلگرام|ورد|اکسل|پینت)",
    r"(?:برنامه|اپلیکیشن|نت\s*پد|ماشین\s*حساب|ماشین‌حساب|نقاشی|فایل\s*منیجر|تنظیمات|مدیر\s*وظایف|اسپاتیفای|واتساپ|تلگرام|ورد|اکسل|پینت).*(?:باز\s*کن|اجرا\s*کن)",
    r"کلیک",
    r"(?:دکمه|کلید).*(?:بزن|فشار)",
    r"تایپ",
    r"(?:پخش|پخش\s*کن|مکث|توقف|بعدی|قبلی).*(?:ویدیو|ویدئو|آهنگ|موسیقی|فیلم|رسانه|صدا)",
    r"(?:ویدیو|ویدئو|آهنگ|موسیقی|فیلم|رسانه).*(?:پخش|play|مکث|توقف)",
    r"(?:صدا|ولوم).*(?:زیاد|کم|بی\s*صدا|قطع)",
)
_WRITE_PATTERNS = (
    r"\b(?:write|save|create|append|note)\b.*\b(?:note|file|markdown|txt)\b",
    r"(یادداشت|ذخیره\s*کن|ذخیره\s*کن|بنویس\s*و\s*ذخیره|فایل\s*بساز)",
)
_SYSTEM_PATTERNS = (
    r"\b(?:free|available|remaining)\s+(?:disk\s+|hard\s+(?:drive|disk)\s+)?(?:space|storage)\b",
    r"\bdisk\s+(?:space|usage|free)\b",
    r"\b(?:how much|how many)\b.*\b(?:space|storage|disk|drive)\b.*\b(?:free|left|available|remain)",
    r"\bdrive\s+[a-z]\b.*\b(?:space|free|storage|size|usage)\b",
    r"\b[a-z]\s*(?:drive\b|:).*\b(?:space|free|storage|size)\b",
    r"(?:فضای\s*(?:آزاد|خالی|دیسک|هارد)|حجم\s*(?:درایو|دیسک|هارد)|درایو\s*[a-z]|(?:درایو|دیسک|هارد).*(?:فضا|حجم|جا|آزاد|خالی)|(?:چقدر|چه\s*قدر|چقد)\s*(?:فضا|حجم|جا).*(?:آزاد|خالی|مونده|داره|دارد|هست|باقی))",
)
_ACTIONABLE_PATTERNS = (
    r"\b(?:open|launch|run|start|click|double[- ]click|tap|type|send|message|reply|press|play|pause|search|find|focus|switch to|scroll|maximize|minimize|close|wait|use|control|automate|show|navigate|download|install)\b",
    r"(?:باز\s*کن|بازش\s*کن|اجرا\s*کن|پیام\s*(?:بده|بفرست)|بفرست|کلیک\s*کن|تایپ\s*کن|پخش\s*کن|پخش|سرچ\s*کن|جست\s*و?\s*جو\s*کن|پیدا\s*کن|بگرد|نشان\s*بده|فوکوس|سوییچ\s*کن|ببند|باز\s*کن|بنویس\s+به|بزن|بفرست|بازش|باز)",
)
_AGENT_PATTERNS = (
    r"\b(?:agent|tool|tools|workspace|multi[- ]step)\b",
    r"(ابزار|ابزارها|ابزارهای|عامل|چند\s*مرحله|چندمرحله|ایجنت)",
)
_GENERAL_TOOLS = (
    "calculator",
    "system_info",
    "open_url",
    "desktop",
    "read_file",
    "search_files",
    "write_note",
)
_CALC_TOOL = "calculator"
_READ_TOOL = "read_file"
_SEARCH_TOOL = "search_files"
_TIME_TOOL = "system_info"
_DISK_TOOL = "system_info"
_OPEN_TOOL = "open_url"
_DESKTOP_TOOL = "desktop"
_WRITE_TOOL = "write_note"


def _matches(patterns: Iterable[str], text: str) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


class Router:
    """Rule-based first-stage router.

    It deliberately stays tiny and predictable. A learned classifier can be
    layered behind the same ``route`` interface later without touching the
    orchestrator or tools.
    """

    def __init__(self, classifier=None):
        self.classifier = classifier

    def route(self, messages: Sequence[Dict[str, Any]], options: Dict[str, Any] | None = None) -> RouteDecision:
        text = self._last_user_text(messages)
        lower = text.strip().lower()
        if not lower:
            return RouteDecision("direct", "empty", confidence=1.0, reason="empty")

        recent_user = " ".join(
            str(m.get("content", ""))
            for m in messages
            if str(m.get("role", "")) == "user"
        )[-800:].lower()
        media_request = bool(
            re.search(
                r"(?:ولاگ|ولگ|ویدیو|ویدئو|کلیپ|آهنگ|موسیقی|فیلم).*(?:بزار|بذار|بگذار|پخش|پلی|بیار)"
                r"|(?:بزار|بذار|بگذار|پخش\s*کن|بیار).*(?:ولاگ|ولگ|ویدیو|ویدئو|کلیپ|آهنگ|موسیقی|فیلم)"
                r"|\b(?:play|put|show|find|get|watch)\b.*\b(?:vlog|video|clip|song|music|movie)\b",
                lower,
            )
        )
        youtube_context = bool(re.search(r"youtube|یوتیوب", recent_user)) and media_request
        browser = _matches(_OPEN_PATTERNS, lower) or youtube_context
        desktop = _matches(_DESKTOP_PATTERNS, lower) and not youtube_context
        if browser and desktop:
            secondary_desktop = re.search(
                r"پیام|پروفایل|چت|کلیک|تایپ|بنویس|بفرست|بزن"
                r"|\b(?:message|profile|chat|click|type|send|reply)\b",
                lower,
            )
            if not secondary_desktop:
                desktop = False
        tools: List[str] = []
        intents: List[str] = []
        if browser:
            intents.append("browser")
            tools.append(_OPEN_TOOL)
        if desktop:
            intents.append("desktop")
            tools.append(_DESKTOP_TOOL)
        if not browser and not desktop and _matches(_FILE_PATTERNS, lower):
            intents.append("file")
            for tool in (_READ_TOOL, _SEARCH_TOOL):
                if tool not in tools:
                    tools.append(tool)
        if _matches(_MATH_PATTERNS, lower):
            intents.append("math")
            if _CALC_TOOL not in tools:
                tools.append(_CALC_TOOL)
        if _matches(_TIME_PATTERNS, lower):
            intents.append("time")
            if _TIME_TOOL not in tools:
                tools.append(_TIME_TOOL)
        if _matches(_SYSTEM_PATTERNS, lower):
            intents.append("system")
            if _DISK_TOOL not in tools:
                tools.append(_DISK_TOOL)
        if _matches(_WRITE_PATTERNS, lower):
            intents.append("write")
            if _WRITE_TOOL not in tools:
                tools.append(_WRITE_TOOL)
        if _matches(_AGENT_PATTERNS, lower) and not tools:
            intents.append("agent")
            tools = list(_GENERAL_TOOLS)
        if not tools and _matches(_ACTIONABLE_PATTERNS, lower):
            intents.append("agent")
            tools = list(_GENERAL_TOOLS)

        classifier = self.classifier
        if not tools and classifier is not None:
            try:
                predicted = classifier(lower)
                if isinstance(predicted, dict) and predicted.get("mode") == "agent":
                    tools = [str(t) for t in predicted.get("tools", [])]
                    intents = [str(predicted.get("intent", "agent"))]
            except Exception:
                pass

        if tools:
            return RouteDecision(
                mode="agent",
                intent="+".join(intents) if intents else "agent",
                tools=tuple(dict.fromkeys(tools)),
                confidence=0.9 if len(intents) == 1 else 0.8,
                reason="rule match",
            )
        return RouteDecision("direct", "chat", confidence=0.85, reason="no tool intent matched")

    @staticmethod
    def _last_user_text(messages: Sequence[Dict[str, Any]]) -> str:
        for message in reversed(messages):
            if str(message.get("role", "")) == "user":
                return str(message.get("content", ""))
        return ""

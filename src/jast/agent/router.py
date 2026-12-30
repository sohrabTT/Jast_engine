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
    r"\b(?:file|files|folder|directory|workspace|read|open|search|find|grep)\b",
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
_WRITE_PATTERNS = (
    r"\b(?:write|save|create|append|note)\b.*\b(?:note|file|markdown|txt)\b",
    r"(یادداشت|ذخیره\s*کن|ذخیره\s*کن|بنویس\s*و\s*ذخیره|فایل\s*بساز)",
)
_AGENT_PATTERNS = (
    r"\b(?:agent|tool|tools|workspace|multi[- ]step)\b",
    r"(ایجنت|ابزار|چند\s*مرحله|مرحله\s*به\s*مرحله)",
)
_CALC_TOOL = "calculator"
_READ_TOOL = "read_file"
_SEARCH_TOOL = "search_files"
_TIME_TOOL = "get_time"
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

        tools: List[str] = []
        intents: List[str] = []
        if _matches(_FILE_PATTERNS, lower):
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
        if _matches(_WRITE_PATTERNS, lower):
            intents.append("write")
            if _WRITE_TOOL not in tools:
                tools.append(_WRITE_TOOL)
        if _matches(_AGENT_PATTERNS, lower) and not tools:
            intents.append("agent")
            tools = [_CALC_TOOL, _TIME_TOOL, _READ_TOOL, _SEARCH_TOOL]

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

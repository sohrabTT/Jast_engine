"""Core data structures shared by the agent runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ActionError(ValueError):
    """Raised when model output is not a valid agent action."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)

    def compact_line(self) -> str:
        props = ", ".join(f'"{k}"' for k in self.parameters)
        return f"- {self.name} {{{props}}}: {self.description}" if props else f"- {self.name} {{}}: {self.description}"


@dataclass
class ToolResult:
    ok: bool
    content: str = ""
    error: Optional[str] = None

    def to_observation(self, limit: int = 600) -> str:
        body = self.content if self.ok else (self.error or "tool failed")
        body = str(body).strip()
        if len(body) > limit:
            body = body[:limit].rstrip() + "\n...[truncated]"
        return ("OK: " if self.ok else "ERROR: ") + body


@dataclass
class Action:
    kind: str  # call | final | ask
    tool: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    question: Optional[str] = None
    text: Optional[str] = None
    raw: str = ""

    def render(self, fmt: str = "json") -> str:
        if fmt == "xml" and self.kind == "call" and self.tool:
            lines = ["<tool_call>", f"<function={self.tool}>"]
            for key, value in self.args.items():
                lines.extend([f"<parameter={key}>", str(value), "</parameter>"])
            lines.extend(["</function>", "</tool_call>"])
            return "\n".join(lines)
        return self.canonical()

    def canonical(self) -> str:
        import json

        if self.kind == "call":
            return json.dumps(
                {"action": "call", "tool": self.tool, "args": self.args},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        if self.kind == "ask":
            return json.dumps(
                {"action": "ask", "question": self.question or ""},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return '{"action":"final"}'


@dataclass
class AgentConfig:
    max_steps: int = 8
    max_decision_tokens: int = 96
    max_final_tokens: int = 512
    decision_temperature: float = 0.0  # greedy: deterministic tool decisions
    decision_top_k: int = 20
    decision_top_p: float = 0.9
    context_token_limit: int = 1536
    observation_limit: int = 600
    workspace_root: Optional[str] = None
    tool_format: str = "xml"  # xml (native LFM3) | json

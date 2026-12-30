"""Offline/online evaluation harness for the local agent."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from .orchestrator import AgentConfig, AgentOrchestrator
from .router import Router

DEFAULT_CASES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "agent_eval.jsonl"


def load_cases(path: Path = DEFAULT_CASES) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def run_offline(cases: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    router = Router()
    results = []
    route_ok = 0
    tool_ok = 0
    agent_total = 0
    for case in cases:
        decision = router.route(case["messages"])
        exp_mode = case.get("expected_mode", "direct")
        exp_tools = list(case.get("expected_tools", []))
        mode_ok = decision.mode == exp_mode
        if exp_mode == "agent":
            agent_total += 1
            tools_match = bool(set(decision.tools)) and set(exp_tools).issubset(set(decision.tools))
            tool_ok += int(tools_match)
        else:
            tools_match = True
        route_ok += int(mode_ok)
        results.append(
            {
                "id": case["id"],
                "expected_mode": exp_mode,
                "mode": decision.mode,
                "expected_tools": exp_tools,
                "tools": list(decision.tools),
                "mode_ok": mode_ok,
                "tools_ok": tools_match,
            }
        )
    total = len(results)
    return {
        "total": total,
        "route_accuracy": round(route_ok / max(total, 1), 4),
        "tool_selection_accuracy": round(tool_ok / max(agent_total, 1), 4) if agent_total else 1.0,
        "agent_cases": agent_total,
        "results": results,
    }


def run_model_eval(
    model: Any,
    tokenizer: Any,
    cases: Iterable[Dict[str, Any]],
    tool_format: str = "xml",
    max_steps: int = 4,
    allow_write: bool = False,
    max_tokens: int = 32,
    progress=None,
) -> Dict[str, Any]:
    router = Router()
    with tempfile.TemporaryDirectory(prefix="c299-agent-eval-") as tmp:
        root = Path(tmp)
        (root / "notes").mkdir(parents=True, exist_ok=True)
        (root / "notes" / "todo.md").write_text("buy milk\ncall ali\n", encoding="utf-8")
        (root / "notes" / "report.md").write_text("quarterly revenue is 120\n", encoding="utf-8")
        agent = AgentOrchestrator(
            model,
            tokenizer,
            router=router,
            config=AgentConfig(workspace_root=str(root), tool_format=tool_format),
        )
        rows = []
        for case in cases:
            decision = router.route(case["messages"])
            expected_mode = case.get("expected_mode", "direct")
            expected_tools = list(case.get("expected_tools", []))
            expected_args = case.get("expected_args") or {}
            expected_contains = str(case.get("expected_final_contains", ""))
            if decision.mode != "agent":
                row = {
                    "id": case["id"],
                    "route_ok": expected_mode == "direct",
                    "tool_ok": expected_mode != "agent",
                    "args_ok": expected_mode != "agent",
                    "final_ok": expected_mode != "agent",
                    "seconds": 0.0,
                    "tools": [],
                    "error": None,
                }
                rows.append(row)
                if progress:
                    progress(row)
                continue
            events: List[Dict[str, Any]] = []
            t0 = time.perf_counter()
            error = None
            try:
                case_allow_write = allow_write or bool(case.get("allow_write", False))
                agent.run(
                    case["messages"],
                    decision,
                    {
                        "tool_format": tool_format,
                        "max_steps": max_steps,
                        "allow_write": case_allow_write,
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                    },
                    lambda ev: events.append(ev) or True,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            seconds = time.perf_counter() - t0
            tool_starts = [e for e in events if e.get("tool_start")]
            tool_results = [e for e in events if e.get("tool_result")]
            text = ""
            for event in events:
                if isinstance(event.get("text"), str):
                    text = event["text"]  # cumulative text events
            final_ok = bool(expected_contains) and expected_contains.lower() in text.lower() if expected_contains else bool(text.strip())
            selected = [e.get("tool_start") for e in tool_starts]
            tool_match = any(t in expected_tools for t in selected) if expected_tools else not selected
            args_ok = True
            if expected_args:
                matched = [e.get("args", {}) for e in tool_starts if e.get("tool_start") in expected_tools]
                args_ok = any(
                    all(str(args.get(k, "")) == str(v) for k, v in expected_args.items())
                    for args in matched
                )
            done = [e for e in events if e.get("done")]
            row = {
                "id": case["id"],
                "route_ok": expected_mode == "agent",
                "tool_ok": tool_match,
                "args_ok": args_ok,
                "final_ok": final_ok if not error else False,
                "seconds": round(seconds, 3),
                "tools": selected,
                "text": text[:300],
                "done": done[-1] if done else None,
                "error": error or next((e.get("error") for e in events if e.get("error")), None),
            }
            rows.append(row)
            if progress:
                progress(row)
        total = len(rows)
        return {
            "total": total,
            "format": tool_format,
            "route_accuracy": round(sum(r["route_ok"] for r in rows) / max(total, 1), 4),
            "tool_selection_accuracy": round(sum(r["tool_ok"] for r in rows) / max(total, 1), 4),
            "args_accuracy": round(sum(r["args_ok"] for r in rows) / max(total, 1), 4),
            "final_accuracy": round(sum(r["final_ok"] for r in rows) / max(total, 1), 4),
            "avg_seconds": round(sum(r["seconds"] for r in rows) / max(total, 1), 3),
            "results": rows,
        }

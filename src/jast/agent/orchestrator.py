"""Deterministic agent orchestrator for a small local model."""

from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..model_lfm3 import LFM3Cache
from .parser import parse_action
from .router import RouteDecision, Router
from .schema import Action, ActionError, AgentConfig, ToolSpec
from .tools import DEFAULT_TOOL_SPECS, ToolContext, derive_open_args, run_tool

logger = logging.getLogger(__name__)
_FAST_FINAL_TOOLS = {"calculator", "system_info", "open_url"}
_PREFIX_CACHE_LIMIT = 8


class AgentOrchestrator:
    """Runs a bounded action loop around the local LFM3 model."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        router: Optional[Router] = None,
        config: Optional[AgentConfig] = None,
        workspace_root: Optional[str] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.router = router or Router()
        self.config = config or AgentConfig()
        if workspace_root is not None:
            self.config.workspace_root = str(workspace_root)
        root = self.config.workspace_root
        self.workspace_root = Path(root) if root else (
            Path(__file__).resolve().parents[3] / "data" / "workspace"
        )
        self._prefix_cache: "OrderedDict[Tuple[Tuple[str, ...], str, str], Tuple[List[int], LFM3Cache]]" = OrderedDict()

    def reset(self) -> None:
        self._prefix_cache.clear()

    def run(
        self,
        messages: Sequence[Dict[str, Any]],
        decision: RouteDecision,
        options: Dict[str, Any],
        emit: Callable[[Dict[str, Any]], bool],
        stop_event: Any = None,
        started_at: Optional[float] = None,
    ) -> None:
        t0 = started_at if started_at is not None else time.perf_counter()
        fmt = str(options.get("tool_format", self.config.tool_format)).lower()
        if fmt not in ("json", "xml"):
            fmt = "json"
        clean = self._clean_messages(messages)
        tool_names = [name for name in decision.tools if name in DEFAULT_TOOL_SPECS]
        if not tool_names:
            tool_names = ["calculator", "system_info", "open_url", "desktop", "read_file", "search_files"]
        specs = {name: DEFAULT_TOOL_SPECS[name] for name in tool_names}
        system_prompt = self._system_prompt(tool_names, fmt)
        original_system = "\n".join(
            str(m.get("content", "")) for m in messages if str(m.get("role", "")) == "system"
        ).strip()
        if original_system:
            system_prompt += "\nContext: " + original_system[:300]
        base_messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        base_messages += clean[-6:]
        transcript: List[Dict[str, str]] = []
        observations: List[Tuple[str, str]] = []
        tools_used: List[str] = []
        timings = {
            "prefix_build_s": 0.0,
            "decision_prefill_s": 0.0,
            "decision_decode_s": 0.0,
            "final_prefill_s": 0.0,
            "final_decode_s": 0.0,
            "tool_s": 0.0,
        }
        decision_tokens = 0
        max_steps = max(1, min(int(options.get("max_steps", self.config.max_steps)), 12))
        allow_write = bool(options.get("allow_write", False))
        ctx = ToolContext(self.workspace_root, allow_write=allow_write)
        steps_done = 0

        def add_decision_stats(info: Dict[str, Any]) -> None:
            nonlocal decision_tokens
            timings["prefix_build_s"] += float(info.get("prefix_build_s", 0.0))
            timings["decision_prefill_s"] += float(info.get("prefill_s", 0.0))
            timings["decision_decode_s"] += float(info.get("decode_s", 0.0))
            decision_tokens += int(info.get("tokens", 0))

        for step in range(max_steps):
            if stop_event is not None and stop_event.is_set():
                self._emit_done(
                    emit, 0, time.perf_counter() - t0, 0.0, True, "agent", steps_done, tools_used,
                    self._extra(timings, decision_tokens, 0),
                )
                return
            fast_browser_args = None
            if step == 0 and "open_url" in tool_names:
                fast_browser_args = derive_open_args(clean)
            if fast_browser_args is not None:
                action = Action(kind="call", tool="open_url", args=fast_browser_args)
                info = {}
                add_decision_stats(info)
            else:
                try:
                    action, info = self._decide(base_messages + transcript, tool_names, specs, stop_event, fmt)
                    add_decision_stats(info)
                except ActionError as first_error:
                    if stop_event is not None and stop_event.is_set():
                        self._emit_done(
                            emit, 0, time.perf_counter() - t0, 0.0, True, "agent", steps_done, tools_used,
                            self._extra(timings, decision_tokens, 0),
                        )
                        return
                    transcript.append(
                        {
                            "role": "user",
                            "content": f"Your last output was invalid ({first_error}). Reply with one valid {fmt.upper()} action only.",
                        }
                    )
                    try:
                        action, info = self._decide(base_messages + transcript, tool_names, specs, stop_event, fmt)
                        add_decision_stats(info)
                    except ActionError as exc:
                        if stop_event is not None and stop_event.is_set():
                            self._emit_done(
                                emit, 0, time.perf_counter() - t0, 0.0, True, "agent", steps_done, tools_used,
                                self._extra(timings, decision_tokens, 0),
                            )
                            return
                        logger.warning("agent decision failed: %s", exc)
                        emit({"error": f"مدل نتوانست دستور معتبر ابزار بسازد: {exc}"})
                        return

            steps_done = step + 1
            if action.kind == "ask":
                question = (action.question or "").strip()
                if question:
                    emit({"text": question})
                self._emit_done(
                    emit, 0, time.perf_counter() - t0,
                    timings["decision_prefill_s"], False, "agent", steps_done, tools_used,
                    self._extra(timings, decision_tokens, 0),
                )
                return
            if action.kind == "final":
                if action.text:
                    emit({"text": action.text})
                    self._emit_done(
                        emit, 0, time.perf_counter() - t0,
                        timings["decision_prefill_s"], False, "agent", steps_done, tools_used,
                        self._extra(timings, decision_tokens, 0),
                    )
                    return
                self._stream_final(
                    clean, observations, options, emit, stop_event, t0,
                    steps_done, tools_used, timings, decision_tokens,
                )
                return

            assert action.tool is not None
            if action.tool == "open_url":
                derived = fast_browser_args if step == 0 else derive_open_args(clean)
                if derived is not None and ("url" in derived or not action.args.get("url")):
                    action.args = derived
            emit({"tool_start": action.tool, "args": action.args, "step": steps_done})
            t_tool = time.perf_counter()
            result = run_tool(action.tool, action.args, ctx)
            timings["tool_s"] += time.perf_counter() - t_tool
            observation = result.to_observation(self.config.observation_limit)
            emit(
                {
                    "tool_result": action.tool,
                    "ok": result.ok,
                    "preview": observation[:180],
                    "step": steps_done,
                }
            )
            observations.append((action.tool, observation))
            tools_used.append(action.tool)

            fast_single = action.tool in _FAST_FINAL_TOOLS or (
                action.tool == "desktop" and self._single_desktop_request(clean)
            )
            if result.ok and fast_single and len(tool_names) == 1:
                answer = self._fixed_tool_answer(action.tool, result.content, clean, action.args)
                emit({"text": answer})
                self._emit_done(
                    emit, 0, time.perf_counter() - t0, timings["decision_prefill_s"],
                    False, "agent", steps_done, tools_used,
                    self._extra(timings, decision_tokens, 0, fixed_answer=True),
                )
                return

            transcript.append({"role": "assistant", "content": action.render(fmt)})
            if fmt == "xml":
                obs_message = f"<tool_response>\n{observation}\n</tool_response>"
            else:
                obs_message = f"OBSERVATION ({action.tool}):\n{observation}"
            transcript.append({"role": "user", "content": obs_message})

        self._stream_final(
            clean, observations, options, emit, stop_event, t0,
            steps_done, tools_used, timings, decision_tokens,
            note="Step limit reached; answer with what is known and say if more is needed.",
        )

    @staticmethod
    def _extra(
        timings: Dict[str, float],
        decision_tokens: int,
        final_tokens: int,
        fixed_answer: bool = False,
    ) -> Dict[str, Any]:
        return {
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "decision_tokens": int(decision_tokens),
            "final_tokens": int(final_tokens),
            "fixed_answer": bool(fixed_answer),
        }

    @staticmethod
    def _fixed_tool_answer(
        tool: str,
        content: str,
        messages: Sequence[Dict[str, Any]],
        args: Optional[Dict[str, Any]] = None,
    ) -> str:
        persian = False
        for message in reversed(messages):
            if str(message.get("role", "")) == "user":
                persian = bool(re.search(r"[\u0600-\u06FF]", str(message.get("content", ""))))
                break
        if tool == "calculator":
            return ("نتیجه: " if persian else "Result: ") + content
        if tool == "system_info":
            query = " ".join(str(v) for v in (args or {}).values()).lower()
            if re.search(r"(disk|drive|space|storage|درایو|دیسک|فضا|هارد|حجم|[a-z]:)", query):
                return ("وضعیت دیسک: " if persian else "Disk status: ") + content
            if re.search(r"(time|date|clock|ساعت|زمان|تاریخ|روز)", query):
                return ("زمان فعلی: " if persian else "Current time: ") + content
            return ("اطلاعات سیستم: " if persian else "System info: ") + content
        if tool == "open_url":
            text = content[7:] if content.startswith("opened ") else content
            return ("باز شد: " if persian else "Opened: ") + text
        if tool == "desktop":
            return ("انجام شد: " if persian else "Done: ") + content
        return content

    @staticmethod
    def _single_desktop_request(messages: Sequence[Dict[str, Any]]) -> bool:
        for message in reversed(messages):
            if str(message.get("role", "")) == "user":
                text = str(message.get("content", "")).lower()
                return not re.search(r"\b(?:and|then|after|also)\b|سپس|بعدش|\sو\s|[,;]", text)
        return False

    def _clean_messages(self, messages: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
        clean: List[Dict[str, str]] = []
        for message in messages:
            role = str(message.get("role", ""))
            content = str(message.get("content", ""))
            if role not in ("system", "user", "assistant"):
                continue
            if not content.strip():
                continue
            clean.append({"role": role, "content": content})
        if not clean or clean[-1]["role"] != "user":
            raise ValueError("messages must end with a user message")
        return clean[-8:]

    def _system_prompt(self, tool_names: Sequence[str], fmt: str) -> str:
        if fmt == "xml":
            example_tool = tool_names[0]
            example_args = {
                "calculator": [("expression", "2+2")],
                "system_info": [("query", "time")],
                "open_url": [("url", "https://www.youtube.com/")],
                "desktop": [("action", "open_app"), ("app", "notepad")],
                "read_file": [("path", "notes/todo.md")],
                "search_files": [("query", "milk")],
                "write_note": [("path", "notes/todo.md")],
            }.get(example_tool, [("param", "value")])
            lines = [
                "You are a general computer-use agent. You can open ANY website or search and control ANY installed app.",
                "Plan and act one tool call at a time; after each tool result, continue until the task is actually done.",
                "For arbitrary apps: open_app with the exact app name, wait/list_windows/focus, then click/type/key.",
                "For messages use desktop send_message(app,contact,text) or do the steps yourself: open app, focus window, search contact, type message, press enter.",
                "If a message recipient is ambiguous or only a relationship word (e.g. my wife/boss), use action=ask for the exact contact name; never guess a recipient.",
                "Never say you cannot open apps or use the desktop: call a tool. Ask only if truly blocked.",
                "Use ONE XML tool call only when needed; otherwise answer normally.",
                "<tool_call>",
                f"<function={example_tool}>",
            ]
            for param_name, param_value in example_args:
                lines.extend([f"<parameter={param_name}>", param_value, "</parameter>"])
            lines.extend([
                "</function>",
                "</tool_call>",
                "Tools:",
            ])
            for name in tool_names:
                spec = DEFAULT_TOOL_SPECS[name]
                args = ", ".join(spec.parameters) or "no args"
                lines.append(f"- {name}({args}): {spec.description}")
            lines.append("Use exact names from this list. Never invent results.")
            return "\n".join(lines)
        lines = [
            "You are a general computer-use agent. You can open ANY website/search and control ANY installed app.",
            "Reply ONLY ONE JSON action, no prose:",
            '{"action":"call","tool":"NAME","args":{...}}',
            '{"action":"final"}',
            '{"action":"ask","question":"..."}',
            "Tools:",
        ]
        for name in tool_names:
            lines.append(DEFAULT_TOOL_SPECS[name].compact_line())
        lines.extend([
            "Plan and act one step at a time; observations show tool results; continue until done.",
            "For arbitrary apps: desktop open_app(app=\"<name from user>\"), wait/list_windows/focus, then click/type/key.",
            "For messages: desktop send_message(app=\"<app>\",contact=\"<person>\",text=\"<message>\") or search contact then type and enter.",
            "If the recipient is ambiguous or only a relationship word (e.g. my wife/boss), ask for the exact contact name; never guess.",
            "Never claim you cannot open apps or use the desktop; use tools. Never invent results. Use final when done.",
        ])
        return "\n".join(lines)

    def _prefix_for(
        self, tool_names: Sequence[str], system_prompt: str, fmt: str
    ) -> Tuple[List[int], LFM3Cache, float]:
        key = (tuple(sorted(tool_names)), system_prompt, fmt)
        cached = self._prefix_cache.get(key)
        if cached is not None:
            self._prefix_cache.move_to_end(key)
            return cached[0], cached[1], 0.0
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}],
            add_generation_prompt=False,
            enable_thinking=False,
        )
        prefix_ids = self.tokenizer.encode(text, add_bos=False)
        cache = LFM3Cache()
        t_prefix = time.perf_counter()
        self.model.forward(prefix_ids, cache=cache, last_token_only=True)
        build_s = time.perf_counter() - t_prefix
        self._prefix_cache[key] = (prefix_ids, cache)
        while len(self._prefix_cache) > _PREFIX_CACHE_LIMIT:
            self._prefix_cache.popitem(last=False)
        return prefix_ids, cache, build_s

    def _prompt_ids(self, messages: List[Dict[str, str]]) -> List[int]:
        text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer.encode(text, add_bos=False)

    def _new_decoder(self, fmt: str):
        try:
            return self.tokenizer.new_incremental_decoder(preserve_tool_tokens=(fmt == "xml"))
        except TypeError:
            return self.tokenizer.new_incremental_decoder()

    def _decide(
        self,
        messages: List[Dict[str, str]],
        tool_names: Sequence[str],
        specs: Dict[str, ToolSpec],
        stop_event: Any,
        fmt: str = "json",
    ) -> Tuple[Action, Dict[str, Any]]:
        full_ids = self._prompt_ids(messages)
        system_text = messages[0]["content"]
        prefix_ids, prefix_cache, prefix_build_s = self._prefix_for(tool_names, system_text, fmt)
        if len(full_ids) >= len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
            cache = prefix_cache.clone()
            new_ids = full_ids[len(prefix_ids):]
        else:
            cache = LFM3Cache()
            new_ids = full_ids
        if not new_ids:
            new_ids = full_ids[-1:]
            cache = LFM3Cache()
        t_prefill = time.perf_counter()
        logits = self.model.forward(new_ids, cache=cache, last_token_only=True)
        prefill_s = time.perf_counter() - t_prefill
        t_decode = time.perf_counter()
        stop_ids = set(self.tokenizer.hidden_ids)
        if fmt == "xml":
            stop_ids -= set(getattr(self.tokenizer, "tool_token_ids", set()))
        stop_ids.add(self.tokenizer.eos_id)
        decoder = self._new_decoder(fmt)
        text = ""
        tokens = 0
        for step in range(self.config.max_decision_tokens):
            if stop_event is not None and stop_event.is_set():
                raise ActionError("generation stopped")
            next_id = int(
                self.model.sample(
                    logits[0],
                    temperature=self.config.decision_temperature,
                    top_k=self.config.decision_top_k,
                    top_p=self.config.decision_top_p,
                    valid_vocab_size=self.tokenizer.vocab_size,
                )
            )
            if next_id in stop_ids:
                break
            tokens += 1
            delta = decoder.add(next_id)
            if delta:
                text = decoder.text
                complete = ("</tool_call>" in text) if fmt == "xml" else ("}" in text)
                if complete:
                    try:
                        action = parse_action(text, tool_names, specs, fmt=fmt)
                        return action, self._finish_decision(action, prefix_build_s, prefill_s, time.perf_counter() - t_decode, tokens, text, fmt)
                    except ActionError:
                        pass
            if step + 1 >= self.config.max_decision_tokens:
                break
            logits = self.model.forward([next_id], cache=cache, last_token_only=True)
        tail = decoder.finish()
        if tail:
            text = decoder.text
        if fmt == "xml" and "<tool_call" not in text and "<|tool_call" not in text and text.strip():
            action = Action("final", text=text.strip(), raw=text)
            return action, self._finish_decision(action, prefix_build_s, prefill_s, time.perf_counter() - t_decode, tokens, text, fmt)
        try:
            action = parse_action(text, tool_names, specs, fmt=fmt)
            return action, self._finish_decision(action, prefix_build_s, prefill_s, time.perf_counter() - t_decode, tokens, text, fmt)
        except ActionError as exc:
            logger.info("agent action parse failed: %s | raw=%r", exc, text[:300])
            raise

    @staticmethod
    def _finish_decision(
        action: Action,
        prefix_build_s: float,
        prefill_s: float,
        decode_s: float,
        tokens: int,
        text: str,
        fmt: str,
    ) -> Dict[str, Any]:
        thinking = text.lstrip().lower().startswith("thinking") or "<think" in text.lower()
        logger.info(
            "agent decide: fmt=%s action=%s tool=%s tokens=%d prefix=%.2fs prefill=%.2fs decode=%.2fs thinking=%s raw=%r",
            fmt, action.kind, action.tool, tokens, prefix_build_s, prefill_s, decode_s, thinking, text[:240],
        )
        return {
            "prefix_build_s": prefix_build_s,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tokens": tokens,
            "thinking": thinking,
            "raw": text,
        }

    def _stream_final(
        self,
        clean_messages: List[Dict[str, str]],
        observations: Sequence[Tuple[str, str]],
        options: Dict[str, Any],
        emit: Callable[[Dict[str, Any]], bool],
        stop_event: Any,
        t0: float,
        steps: int,
        tools_used: Sequence[str],
        timings: Dict[str, float],
        decision_tokens: int,
        note: Optional[str] = None,
    ) -> None:
        max_tokens = max(1, min(int(options.get("max_tokens", self.config.max_final_tokens)), 2048))
        temperature = max(0.0, min(float(options.get("temperature", 0.65)), 2.0))
        top_k = max(0, min(int(options.get("top_k", 40)), 256))
        top_p = max(0.01, min(float(options.get("top_p", 0.92)), 1.0))

        system_parts = [
            "You are C299 Chat. Answer the user's request in their language using the tool observations when relevant. Do not invent data."
        ]
        original_system = "\n".join(
            str(m.get("content", "")) for m in clean_messages if m.get("role") == "system"
        ).strip()
        if original_system:
            system_parts.append(original_system[:400])
        if observations:
            chunks = []
            for tool, observation in observations[-4:]:
                chunks.append(f"[{tool}]\n{observation}")
            obs_text = "\n\n".join(chunks)
            if len(obs_text) > 1600:
                obs_text = obs_text[:1600].rstrip() + "\n...[truncated]"
            system_parts.append("Tool observations:\n" + obs_text)
        if note:
            system_parts.append(note)
        final_messages: List[Dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(system_parts)}
        ]
        final_messages += [m for m in clean_messages if m.get("role") != "system"]

        prompt_ids = self._prompt_ids(final_messages)
        if len(prompt_ids) > self.config.context_token_limit:
            last_user = final_messages[-1]
            trimmed_system = {"role": "system", "content": system_parts[0]}
            if observations:
                tool, observation = observations[-1]
                trimmed_system["content"] += f"\n\n[{tool}]\n{observation[:600]}"
            keep = [trimmed_system, last_user]
            prompt_ids = self._prompt_ids(keep)
            if len(prompt_ids) > self.config.context_token_limit:
                prompt_ids = self._prompt_ids([last_user])
            logger.info("agent final prompt trimmed to %d tokens", len(prompt_ids))

        cache = LFM3Cache()
        t_prefill = time.perf_counter()
        logits = self.model.forward(prompt_ids, cache=cache, last_token_only=True)
        timings["final_prefill_s"] += time.perf_counter() - t_prefill
        stop_ids = set(self.tokenizer.hidden_ids)
        stop_ids.add(self.tokenizer.eos_id)
        decoder = self._new_decoder("json")
        gen_count = 0
        stopped = False
        full_text = ""
        t_decode = time.perf_counter()
        try:
            for step in range(max_tokens):
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                next_id = int(
                    self.model.sample(
                        logits[0],
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        valid_vocab_size=self.tokenizer.vocab_size,
                    )
                )
                if next_id in stop_ids:
                    break
                gen_count += 1
                delta = decoder.add(next_id)
                if delta:
                    full_text = decoder.text
                    if not emit({"text": full_text}):
                        stopped = True
                        break
                if step + 1 >= max_tokens:
                    break
                logits = self.model.forward([next_id], cache=cache, last_token_only=True)
            tail = decoder.finish()
            if tail and not stopped:
                full_text = decoder.text
                emit({"text": full_text})
        except Exception as exc:
            logger.error("agent final generation failed: %s", exc)
            emit({"error": f"خطای تولید پاسخ: {type(exc).__name__}: {exc}"})
            return
        timings["final_decode_s"] += time.perf_counter() - t_decode
        elapsed = time.perf_counter() - t0
        self._emit_done(
            emit, gen_count, elapsed, timings["final_prefill_s"], stopped, "agent",
            steps, tools_used, self._extra(timings, decision_tokens, gen_count),
        )

    def _emit_done(
        self,
        emit: Callable[[Dict[str, Any]], bool],
        tokens: int,
        elapsed: float,
        prefill_s: float,
        stopped: bool,
        mode: str,
        steps: int,
        tools_used: Sequence[str],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "done": True,
            "mode": mode,
            "tokens": tokens,
            "seconds": round(elapsed, 3),
            "prefill_seconds": round(prefill_s, 3),
            "tok_s": round(tokens / max(elapsed, 1e-6), 2),
            "stopped": stopped,
            "steps": steps,
            "tools": list(tools_used),
        }
        if extra:
            payload.update(extra)
        emit(payload)

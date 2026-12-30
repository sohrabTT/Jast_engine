"""Unit tests for the local agent layer: router, parser, tools, cache, loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jast.agent.eval import load_cases, run_offline
from jast.agent.orchestrator import AgentConfig, AgentOrchestrator
from jast.agent.parser import parse_action
from jast.agent.router import RouteDecision, Router
from jast.agent.schema import ActionError, ToolSpec
from jast.agent.tools import ToolContext, run_tool
from jast.model_lfm3 import LFM3Cache


def _user(text):
    return [{"role": "user", "content": text}]


def test_router_direct_and_tool_intents():
    router = Router()
    assert router.route(_user("سلام حال شما چطوره؟")).mode == "direct"
    assert router.route(_user("یک شعر کوتاه بگو")).mode == "direct"
    r = router.route(_user("فایل notes/todo.md را بخوان"))
    assert r.mode == "agent" and "read_file" in r.tools
    r = router.route(_user("calculate 17*23"))
    assert r.mode == "agent" and r.tools == ("calculator",)
    r = router.route(_user("ساعت چند است؟"))
    assert r.mode == "agent" and "get_time" in r.tools
    r = router.route(_user("این را در یک یادداشت ذخیره کن"))
    assert r.mode == "agent" and "write_note" in r.tools


def test_parser_extracts_fenced_and_noisy_json():
    specs = {"calculator": ToolSpec("calculator", "math", {"expression": {"required": True}})}
    action = parse_action(
        'Sure:\n```json\n{"action":"call","tool":"calculator","args":{"expression":"2+2"}}\n```',
        ["calculator"],
        specs,
    )
    assert action.kind == "call" and action.tool == "calculator"
    assert action.args == {"expression": "2+2"}
    action = parse_action('I will answer. {"action":"final"}', ["calculator"], specs)
    assert action.kind == "final"
    action = parse_action('{"action":"ask","question":"کدام فایل؟"}', ["calculator"], specs)
    assert action.kind == "ask" and "فایل" in action.question
    # trailing comma tolerance
    action = parse_action('{"action":"call","tool":"calculator","args":{"expression":"1+1",},}', ["calculator"], specs)
    assert action.kind == "call"
    # common weak-model shorthand: action equals tool name / expression at top level
    action = parse_action('{"action":"calculate","expression":"3*4"}', ["calculator"], specs)
    assert action.kind == "call" and action.tool == "calculator" and action.args == {"expression": "3*4"}
    with pytest.raises(ActionError):
        parse_action('{"action":"call","tool":"read_file","args":{"path":"x"}}', ["calculator"], specs)
    with pytest.raises(ActionError):
        parse_action('{"action":"call","tool":"calculator","args":{}}', ["calculator"], specs)
    with pytest.raises(ActionError):
        parse_action("not json at all", ["calculator"], specs)


def test_xml_action_parser_and_prompt_format(tmp_path):
    specs = {
        "calculator": ToolSpec("calculator", "math", {"expression": {"required": True}}),
    }
    xml = (
        "<tool_call>\n<function=calculator>\n"
        "<parameter=expression>\n17*23\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    action = parse_action(xml, ["calculator"], specs, fmt="xml")
    assert action.kind == "call" and action.tool == "calculator"
    assert action.args == {"expression": "17*23"}
    rendered = action.render("xml")
    assert "<tool_call>" in rendered and "<function=calculator>" in rendered
    with pytest.raises(ActionError):
        parse_action("plain answer", ["calculator"], specs, fmt="xml")


def test_eval_fixture_offline_metrics():
    cases = load_cases()
    assert 50 <= len(cases) <= 100
    report = run_offline(cases)
    assert report["route_accuracy"] >= 0.95
    assert report["tool_selection_accuracy"] >= 0.95


def test_holdout_fixture_is_valid_and_unseen_size():
    holdout = load_cases(Path(__file__).resolve().parent / "fixtures" / "agent_holdout.jsonl")
    assert len(holdout) == 20
    assert all({"id", "messages", "expected_mode"} <= set(c) for c in holdout)


def test_builtin_tools_safety_and_workspace(tmp_path):
    root = tmp_path / "workspace"
    ctx = ToolContext(root)
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "todo.md").write_text("buy milk\ncall ali\n", encoding="utf-8")
    (root / "secret.txt").write_text("top secret", encoding="utf-8")

    res = run_tool("calculator", {"expression": "17*23"}, ctx)
    assert res.ok and "391" in res.content
    res = run_tool("calculator", {"expression": "sqrt(81)+2^3"}, ctx)
    assert res.ok and "17" in res.content
    res = run_tool("calculator", {"expression": "۱۲۵ * ۸"}, ctx)
    assert res.ok and "1000" in res.content
    res = run_tool("calculator", {"expression": "__import__('os').system('echo bad')"}, ctx)
    assert not res.ok

    res = run_tool("read_file", {"path": "notes/todo.md"}, ctx)
    assert res.ok and "buy milk" in res.content
    res = run_tool("read_file", {"path": "../secret.txt"}, ctx)
    assert not res.ok
    res = run_tool("read_file", {"path": str(tmp_path / "outside.txt")}, ctx)
    assert not res.ok
    res = run_tool("read_file", {"path": "missing.md"}, ctx)
    assert not res.ok

    res = run_tool("search_files", {"query": "ali"}, ctx)
    assert res.ok and "notes/todo.md" in res.content

    res = run_tool("write_note", {"path": "notes/new.md", "content": "hello"}, ctx)
    assert not res.ok  # write not allowed by default
    ctx.allow_write = True
    res = run_tool("write_note", {"path": "notes/new.md", "content": "hello"}, ctx)
    assert res.ok and (root / "notes" / "new.md").read_text(encoding="utf-8") == "hello"
    res = run_tool("write_note", {"path": "../escape.md", "content": "no"}, ctx)
    assert not res.ok
    res = run_tool("get_time", {}, ctx)
    assert res.ok and len(res.content) > 8


def test_cache_clone_is_independent():
    cache = LFM3Cache(pos=3, kv_len={2: 3}, k={2: np.ones((4, 2), dtype=np.float32)}, conv={0: np.zeros((6, 4), dtype=np.float32)})
    clone = cache.clone()
    cache.k[2][0, 0] = 99
    cache.pos = 10
    assert clone.pos == 3 and clone.k[2][0, 0] == 1
    assert clone.kv_len == {2: 3}


class _FakeTok:
    vocab_size = 257
    hidden_ids = {0}
    eos_id = 0

    def apply_chat_template(self, messages, add_generation_prompt=True, enable_thinking=False, system_prompt=None):
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def encode(self, text, add_bos=False):
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=False):
        raw = bytes(max(0, int(i) - 1) for i in ids if int(i) > 0)
        return raw.decode("utf-8", errors="replace")

    def new_incremental_decoder(self):
        tok = self

        class _Dec:
            def __init__(self):
                self.ids = []
                self.text = ""

            def add(self, token_id):
                self.ids.append(int(token_id))
                self.text = tok.decode(self.ids, skip_special_tokens=True)
                return self.text

            def finish(self):
                return ""

        return _Dec()


class _FakeModel:
    def __init__(self, tok, multi_step=False):
        self.tok = tok
        self.multi_step = multi_step
        self.script = []
        self.prompts = []

    def forward(self, input_ids, cache=None, last_token_only=False):
        if cache is not None:
            cache.pos += len(input_ids)
        if len(input_ids) > 1:
            text = self.tok.decode(input_ids)
            self.prompts.append(text)
            self.script = []
            if "Tool observations:" in text:
                self.script = self.tok.encode("saved 42")
            elif "OBSERVATION (write_note)" in text:
                self.script = self.tok.encode('{"action":"final"}')
            elif "OBSERVATION" in text:
                if self.multi_step:
                    action = {"action": "call", "tool": "write_note", "args": {"path": "notes/calc.md", "content": "6*7 = 42"}}
                    self.script = self.tok.encode(json.dumps(action, separators=(",", ":")))
                else:
                    self.script = self.tok.encode('{"action":"final"}')
            else:
                self.script = self.tok.encode('{"action":"call","tool":"calculator","args":{"expression":"6*7"}}')
        return np.zeros((1, self.tok.vocab_size), dtype=np.float32)

    def sample(self, logits, temperature, top_k, top_p, valid_vocab_size=None):
        return self.script.pop(0) if self.script else 0


def test_orchestrator_tool_loop_with_fake_model(tmp_path):
    tok = _FakeTok()
    model = _FakeModel(tok)
    agent = AgentOrchestrator(
        model, tok, config=AgentConfig(max_steps=3, max_decision_tokens=200, max_final_tokens=4, workspace_root=str(tmp_path))
    )
    events = []
    decision = RouteDecision("agent", "math", ("calculator",), 0.9)
    agent.run(_user("6*7 چند است؟"), decision, {"tool_format": "json"}, lambda e: events.append(e) or True)
    assert any(e.get("tool_start") == "calculator" for e in events)
    assert any(e.get("tool_result") == "calculator" and e.get("ok") for e in events)
    text = "".join(e.get("text", "") for e in events)
    assert "42" in text
    done = [e for e in events if e.get("done")][-1]
    assert done["mode"] == "agent" and done["tools"] == ["calculator"]
    assert done.get("fixed_answer") is True
    assert len(model.prompts) >= 2  # system prefix + decision
    assert "timings" in done


def test_orchestrator_continues_after_calculator_when_note_requested(tmp_path):
    tok = _FakeTok()
    model = _FakeModel(tok, multi_step=True)
    agent = AgentOrchestrator(
        model, tok, config=AgentConfig(max_steps=4, max_decision_tokens=200, max_final_tokens=10, workspace_root=str(tmp_path))
    )
    events = []
    decision = RouteDecision("agent", "math+write", ("calculator", "write_note"), 0.9)
    agent.run(
        _user("17*23 را حساب کن و در یادداشت بنویس"),
        decision,
        {"tool_format": "json", "allow_write": True},
        lambda e: events.append(e) or True,
    )
    started = [e.get("tool_start") for e in events if e.get("tool_start")]
    assert started == ["calculator", "write_note"]
    note = tmp_path / "notes" / "calc.md"
    assert note.is_file() and "42" in note.read_text(encoding="utf-8")
    assert any(e.get("tool_result") == "write_note" and e.get("ok") for e in events)
    done = [e for e in events if e.get("done")][-1]
    assert done["tools"] == ["calculator", "write_note"]
    assert done.get("fixed_answer") is not True

# Changelog

All notable changes to Jast Engine will be documented in this file.

## [Unreleased]

### Added
- Deterministic local agent runtime (router, safe tools, bounded loop, XML/JSON parser, eval harness)
- Generalized `system_info` tool (`time`, `disk`, `memory`, `cpu`, `os`) with English/Persian routing, replacing separate per-topic time/disk tools
- `open_url` tool with English/Persian browser intent routing to open http/https URLs or YouTube/Google searches in Chrome (or the default browser)
- `desktop` tool for local GUI control: open apps (notepad, calculator, paint, explorer, settings, etc.), click controls by text (UIAutomation) or coordinates, type text, press keys, media play/pause/next/volume, list/focus windows, and scroll
- General model-driven desktop automation: arbitrary installed app launch (PATH, App Paths registry, Start Menu shortcuts), generic `send_message(app, contact, text)`, `wait`, and `sequence` batch actions; actionable requests route to the full general tool set instead of fixed phrase/site lists
- Agent mode integrated into C299 Chat UI with inline tool trace, route chip, opt-in file-write toggle, and persisted preferences
- `tool_format`, `allow_write`, and `max_steps` pass-through on the HTTP agent endpoints
- Agent tests for HTTP option parsing, clean stop handling, bounded prefix cache, reset behavior, and UI wiring

### Changed
- Agent stop requests end the loop cleanly instead of surfacing a parse error
- Agent prefix KV cache is bounded (LRU, 8 entries) and cleared by `/api/reset`
- Long final-answer prompts keep a compact observation block instead of dropping all tool context
- Agent loop default raised to 8 steps (12 with `max_steps`) and system prompts now explicitly support arbitrary apps, chat message workflows, and step-by-step computer use
- `open_url` natural-language search extraction strips punctuation and common Persian/English command filler words
- Chat UI chat persistence stores plain message/trace data and fixes `top_p` payload value

### Fixed
- `/api/chat` and `/api/agent/chat` now honor `tool_format` as documented

### Initial
- Initial MVP skeleton with Python package structure
- Inference engine with prefill and decode loop
- Mock model for pipeline testing
- Whitespace tokenizer placeholder
- KV cache implementation
- CPU backend placeholder
- HTTP API with OpenAI-compatible endpoints
- CLI with generate, serve, and benchmark commands
- Benchmark harness
- Configuration file support
- Unit tests for core components
- Documentation (architecture, ADRs, target models)

## [0.1.0] - 2026-12-24

### Initial Release
- Project inception
- MVP skeleton implementation

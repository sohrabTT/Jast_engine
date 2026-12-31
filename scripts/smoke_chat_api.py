"""Smoke-test the C299 Chat HTTP API (wait for ready, stream, multi-turn)."""

from __future__ import annotations

import json
import sys
import time
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
BASE = f"http://127.0.0.1:{PORT}"


def wait_ready(timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE + "/api/status", timeout=1) as r:
                data = json.loads(r.read())
            if data.get("ready"):
                print("ready:", data, flush=True)
                return
            if data.get("error"):
                raise SystemExit("model error: " + str(data["error"]))
        except SystemExit:
            raise
        except Exception:
            pass
        time.sleep(1.0)
    raise SystemExit("timeout waiting for ready")


def stream(messages, max_tokens=24, endpoint="/api/chat", extra=None):
    payload = {"messages": messages, "max_tokens": max_tokens}
    if extra:
        payload.update(extra)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST")
    text, done, errors, events = "", None, [], []
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            events.append(ev)
            if "error" in ev:
                errors.append(ev["error"])
            if "text" in ev:
                text = ev["text"]
            if ev.get("done"):
                done = ev
    return text, done, errors, time.time() - t0, events


def main() -> None:
    wait_ready()
    text, done, errors, elapsed, _ = stream([{"role": "user", "content": "What is 2+2? Reply with one short sentence."}], 16)
    print("turn1:", repr(text), "done:", done, "errors:", errors, "wall:", round(elapsed, 2), flush=True)
    text2, done2, errors2, elapsed2, _ = stream(
        [
            {"role": "user", "content": "What is 2+2? Reply with one short sentence."},
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Say that again in Persian, very short."},
        ],
        24,
    )
    print("turn2:", repr(text2), "done:", done2, "errors:", errors2, "wall:", round(elapsed2, 2), flush=True)
    agent_text, agent_done, agent_errors, agent_elapsed, events = stream(
        [{"role": "user", "content": "Calculate 17*23"}],
        16,
        endpoint="/api/agent/chat",
        extra={"tool_format": "xml", "max_steps": 4},
    )
    route = next((e.get("route") for e in events if e.get("route")), None)
    tools = [e.get("tool_start") for e in events if e.get("tool_start")]
    print(
        "agent:", repr(agent_text), "route:", route, "tools:", tools,
        "done:", agent_done, "errors:", agent_errors, "wall:", round(agent_elapsed, 2), flush=True,
    )


if __name__ == "__main__":
    main()

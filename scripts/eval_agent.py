"""Evaluate the local agent router (offline) or full model tool loop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jast.agent.eval import DEFAULT_CASES, load_cases, run_model_eval, run_offline


def main() -> int:
    parser = argparse.ArgumentParser(description="C299 local agent evaluation")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "LFM3-1.7B-Q4_K_M.gguf")
    parser.add_argument("--format", choices=("json", "xml"), default="xml")
    parser.add_argument("--offline", action="store_true", help="Only evaluate the rule router (fast)")
    parser.add_argument("--only-agent", action="store_true", help="Only run cases routed to tools")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--allow-write", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.verbose:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    cases = load_cases(args.cases)
    if args.offline:
        report = run_offline(cases)
    else:
        from jast.gguf_tokenizer import GGUFTokenizer
        from jast.model_lfm3 import LFM3Model

        if args.only_agent:
            from jast.agent.router import Router

            router = Router()
            cases = [c for c in cases if router.route(c["messages"]).mode == "agent"]
        if args.limit:
            cases = cases[: args.limit]
        model = LFM3Model()
        model.load(str(args.model))
        tok = GGUFTokenizer(args.model, metadata=model.metadata)
        def progress(row):
            print(
                f"[eval] {row['id']}: tool_ok={row['tool_ok']} args_ok={row['args_ok']} "
                f"final_ok={row['final_ok']} {row['seconds']}s {row.get('tools')} "
                f"err={row.get('error')}",
                flush=True,
            )

        report = run_model_eval(
            model, tok, cases, tool_format=args.format,
            max_steps=args.max_steps, allow_write=args.allow_write,
            max_tokens=args.max_tokens, progress=progress,
        )
    summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

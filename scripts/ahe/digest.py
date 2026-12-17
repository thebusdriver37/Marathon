#!/usr/bin/env python3
"""Condense inner-set trials into reports a proposer can read.

Refuses any task outside the inner set, so held-out traces never reach a report
by accident. Output keeps the agent's actions and the grader's verdict; test
source is left out so lessons come from behaviour, not expected answers.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

AHE_ROOT = Path("/home/deforest/AI/cache/marathon-ahe")


def clip(text, head: int, tail: int = 0) -> str:
    text = str(text or "").strip()
    if len(text) <= head + tail:
        return text
    return text[:head] + f"\n...[{len(text) - head - tail} chars cut]...\n" + (text[-tail:] if tail else "")


def tool_text(call: dict) -> str:
    arguments = call.get("arguments")
    if isinstance(arguments, dict):
        arguments = arguments.get("cmd") or arguments.get("command") or arguments.get("input") or json.dumps(arguments)
    return f"{call.get('function_name', 'tool')}: {arguments}"


def observations(step: dict) -> str:
    results = (step.get("observation") or {}).get("results") or []
    return "\n".join(str(item.get("content", "")) for item in results if isinstance(item, dict))


def grader(trial: Path) -> str:
    path = trial / "verifier/ctrf.json"
    if not path.is_file():
        return "no structured grader result"
    tests = json.loads(path.read_text()).get("results", {}).get("tests", [])
    lines = [f"{sum(t.get('status') == 'passed' for t in tests)}/{len(tests)} checks passed"]
    for test in tests:
        if test.get("status") != "passed":
            lines.append(f"FAILED {test.get('name')}: {clip(test.get('message') or test.get('trace'), 500)}")
    return "\n".join(lines[:9])


def report(trial: Path, row: dict, limit: int) -> str:
    steps = json.loads((trial / "agent/trajectory.json").read_text())["steps"]
    user = next((s for s in steps if s.get("source") == "user" and "<environment_context>" not in str(s.get("message"))), {})
    agent = [s for s in steps if s.get("source") == "agent"]
    out = [f"# {row['task']} ({row['outcome']})",
           f"{row['difficulty']}, limit {int(row['limit_s'])} s, used {row['agent_s']:.0f} s, {len(agent)} steps, "
           f"{row['tok_out']} output tokens, recoveries {row['recoveries']}",
           "\n## Task\n" + clip(user.get("message"), 2500), "\n## Actions"]
    shown = agent if len(agent) <= limit else agent[:limit // 2] + agent[-limit // 2:]
    for step in shown:
        if len(agent) > limit and step is agent[-limit // 2]:
            out.append(f"\n...[{len(agent) - limit} steps omitted]...")
        message = re.sub(r"\s+", " ", str(step.get("message") or "")).strip()
        calls = step.get("tool_calls") or []
        if message:
            out.append(f"\n[{step['step_id']}] says: {clip(message, 400, 100)}")
        for call in calls:
            out.append(f"[{step['step_id']}] runs: {clip(tool_text(call), 500)}")
        result = observations(step)
        if result:
            out.append(f"[{step['step_id']}] result: {clip(result, 250, 350)}")
    final = agent[-1] if agent else {}
    out += ["\n## Final message\n" + clip(final.get("message"), 1500), "\n## Grader\n" + grader(trial)]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=70)
    args = parser.parse_args()
    sets = json.loads((AHE_ROOT / "analysis/sets.json").read_text())
    allowed = set(sets["inner"]) | set(sets["canaries"])
    scores = {row["task"]: row for row in json.loads((AHE_ROOT / "runs" / args.run / "scores.json").read_text())}
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        if task not in allowed:
            raise SystemExit(f"refusing {task}: not in the inner set")
        row = scores[task]
        trial = AHE_ROOT / "runs" / args.run / "jobs" / args.run / row["trial"]
        (args.out / f"{task}.md").write_text(report(trial, row, args.steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

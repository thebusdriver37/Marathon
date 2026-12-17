#!/usr/bin/env python3
"""Measure why inner-set trials failed. Refuses held-out tasks, like digest.py."""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

AHE_ROOT = Path("/home/deforest/AI/cache/marathon-ahe")
WALL = re.compile(r"Wall time: ([0-9.]+) seconds")
EXIT = re.compile(r"(?:Process exited with code|Exit code:) (\d+)")


def features(run_dir: Path, row: dict) -> dict:
    trial = run_dir / "jobs" / run_dir.name / row["trial"]
    steps = json.loads((trial / "agent/trajectory.json").read_text())["steps"]
    model_ms = 0.0
    trace = run_dir / "traces" / f"{row['trial']}.jsonl"
    if trace.is_file():
        for line in trace.read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "router.response.completed":
                model_ms += event["data"].get("backend_ms") or 0
    commands: collections.Counter = collections.Counter()
    tool_s, longest, failures, calls, patch_fail, polls = 0.0, 0.0, 0, 0, 0, 0
    for step in steps:
        if step.get("source") != "agent":
            continue
        for call in step.get("tool_calls") or []:
            calls += 1
            arguments = call.get("arguments")
            text = arguments.get("cmd") if isinstance(arguments, dict) else None
            commands[str(text or arguments)[:200]] += 1
            polls += call.get("function_name") == "write_stdin"
        results = (step.get("observation") or {}).get("results") or []
        for result in results:
            content = str(result.get("content", "")) if isinstance(result, dict) else ""
            wall = WALL.search(content)
            if wall:
                seconds = float(wall.group(1))
                tool_s += seconds
                longest = max(longest, seconds)
            code = EXIT.search(content)
            failures += bool(code and code.group(1) != "0")
            patch_fail += "apply_patch verification failed" in content or "Failed to find expected lines" in content
    checks = None
    ctrf = trial / "verifier/ctrf.json"
    if ctrf.is_file():
        tests = json.loads(ctrf.read_text()).get("results", {}).get("tests", [])
        checks = [sum(t.get("status") == "passed" for t in tests), len(tests)]
    agent_s = row["agent_s"] or 1
    return {**{k: row[k] for k in ("task", "trial", "arm", "outcome", "limit_s", "agent_s", "tok_out", "turns")},
            "model_share": model_ms / 1000 / agent_s, "tool_share": tool_s / agent_s, "longest_tool_s": longest,
            "calls": calls, "failed_calls": failures, "patch_failures": patch_fail, "polls": polls,
            "repeat_max": max(commands.values(), default=0), "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_dir = AHE_ROOT / "runs" / args.run
    sets = json.loads((AHE_ROOT / "analysis/sets.json").read_text())
    allowed = set(sets["inner"]) | set(sets["canaries"])
    rows = [r for r in json.loads((run_dir / "scores.json").read_text()) if r["task"] in allowed]
    args.out.write_text(json.dumps([features(run_dir, r) for r in rows], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

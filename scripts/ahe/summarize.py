#!/usr/bin/env python3
"""Score a rollout from Harbor results. Aggregates only, so reading the report
never exposes held-out trace content to whoever proposes the next edit."""
from __future__ import annotations

import argparse
import collections
import json
import math
import tomllib
from datetime import datetime
from pathlib import Path

AHE_ROOT = Path("/home/deforest/AI/cache/marathon-ahe")
RECOVERY_WORDS = ("recovery", "stalled", "protocol")
UNSCORED = ("infra", "ungraded")


def seconds(block: dict | None) -> float | None:
    if not block or not block.get("started_at") or not block.get("finished_at"):
        return None
    parse = lambda value: datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (parse(block["finished_at"]) - parse(block["started_at"])).total_seconds()


def classify(result: dict) -> str:
    """Only an agent timeout or a graded result is evidence about the model."""
    exception = (result.get("exception_info") or {}).get("exception_type")
    verifier = result.get("verifier_result")
    reward = ((verifier or {}).get("rewards") or {}).get("reward")
    if exception == "AgentTimeoutError":
        return "pass" if reward == 1.0 else "timeout"
    if exception or reward is None:
        return "infra"
    return "pass" if reward == 1.0 else "wrong"


def outcome(result: dict, trial: Path) -> str:
    """The grader downloads its tools, so a network error there says nothing about the agent."""
    label = classify(result)
    if label == "wrong" and not (trial / "verifier/ctrf.json").is_file():
        return "ungraded"
    return label


def load(run_dir: Path, tasks_dir: Path) -> list[dict]:
    rows = []
    for path in sorted((run_dir / "jobs").glob(f"{run_dir.name}/*/result.json")):
        result = json.loads(path.read_text())
        name = result.get("task_name", path.parent.name.split("__")[0]).split("/")[-1]
        task = tomllib.loads((tasks_dir / name / "task.toml").read_text())
        agent = result.get("agent_result") or {}
        trace = run_dir / "traces" / f"{path.parent.name}.jsonl"
        turns = recoveries = compactions = 0
        if trace.is_file():
            for line in trace.read_text().splitlines():
                event = json.loads(line)["event"]
                turns += event == "router.response.completed"
                recoveries += any(word in event for word in RECOVERY_WORDS)
                compactions += "compact" in event
        worker = path.parent / "agent" / "worker.json"
        rows.append({
            "task": name, "trial": path.parent.name, "outcome": outcome(result, path.parent),
            "difficulty": task["metadata"].get("difficulty"), "category": task["metadata"].get("category"),
            "limit_s": task["agent"]["timeout_sec"], "agent_s": seconds(result.get("agent_execution")),
            "tok_out": agent.get("n_output_tokens"), "tok_in": agent.get("n_input_tokens"),
            "turns": turns, "recoveries": recoveries, "compactions": compactions,
            "gpu": json.loads(worker.read_text())["gpu"] if worker.is_file() else None,
            "arm": json.loads(worker.read_text()).get("arm", "base") if worker.is_file() else None,
            "exception": (result.get("exception_info") or {}).get("exception_type"),
        })
    return rows


def rate(rows: list[dict]) -> str:
    n = len(rows)
    if not n:
        return "n/a"
    p = sum(row["outcome"] == "pass" for row in rows) / n
    return f"{100 * p:.1f}% ± {100 * math.sqrt(p * (1 - p) / n):.1f} ({round(p * n)}/{n})"


def report(rows: list[dict]) -> str:
    graded = [row for row in rows if row["outcome"] not in UNSCORED]
    outcomes = collections.Counter(row["outcome"] for row in rows)
    lines = [f"Trials {len(rows)}; graded {len(graded)}; outcomes {dict(outcomes)}",
             f"Pass rate (graded, ±1 SE): {rate(graded)}"]
    for key in ("arm", "difficulty", "category", "limit_s", "gpu"):
        lines.append(f"\nBy {key}:")
        groups = collections.defaultdict(list)
        for row in graded:
            groups[row[key]].append(row)
        for value, members in sorted(groups.items(), key=lambda item: str(item[0])):
            timeouts = sum(row["outcome"] == "timeout" for row in members)
            lines.append(f"  {value}: {rate(members)}, timeouts {timeouts}")
    used = [row for row in graded if row["agent_s"] and row["outcome"] != "timeout"]
    if used:
        lines.append(f"\nFinished before the limit: median {sorted(r['agent_s'] for r in used)[len(used) // 2] / 60:.1f} min")
    lines.append(f"Output tokens total: {sum(row['tok_out'] or 0 for row in rows):,}; "
                 f"recoveries {sum(row['recoveries'] for row in rows)}; "
                 f"compaction events {sum(row['compactions'] for row in rows)}")
    infra = [f"{row['task']}: {row['exception'] or 'grader could not run'}" for row in rows if row["outcome"] in UNSCORED]
    if infra:
        lines += ["\nInfrastructure failures, not scored:", *[f"  {entry}" for entry in infra]]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    args = parser.parse_args()
    run_dir = AHE_ROOT / "runs" / args.run
    rows = load(run_dir, AHE_ROOT / "tb2/terminal-bench")
    (run_dir / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")
    text = report(rows)
    (run_dir / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

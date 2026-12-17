#!/usr/bin/env python3
"""Score an interleaved run: per-task flips against base and per-edit predictions."""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

AHE_ROOT = Path("/home/deforest/AI/cache/marathon-ahe")
UNSCORED = ("infra", "ungraded")


def tally(rows: list[dict]) -> dict:
    """task -> arm -> passes and graded attempts."""
    table: dict = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for row in rows:
        if row["outcome"] not in UNSCORED:
            cell = table[row["task"]][row["arm"]]
            cell[0] += row["outcome"] == "pass"
            cell[1] += 1
    return table


def majority(cell: list[int]) -> bool:
    return cell[0] * 2 > cell[1]


def arm_total(rows: list[dict], arm: str) -> dict:
    members = [row for row in rows if row["arm"] == arm and row["outcome"] not in UNSCORED]
    passes = sum(row["outcome"] == "pass" for row in members)
    n = len(members) or 1
    return {"passes": passes, "graded": len(members), "pass_rate": passes / n,
            "se": math.sqrt(passes / n * (1 - passes / n) / n),
            "tok_out": sum(row["tok_out"] or 0 for row in members) / n,
            "agent_s": sum(row["agent_s"] or 0 for row in members) / n,
            "timeouts": sum(row["outcome"] == "timeout" for row in members),
            "wrong": sum(row["outcome"] == "wrong" for row in members)}


def score_edits(entries: list[dict], table: dict, arm: str, base: str) -> dict:
    verdicts = {}
    for entry in entries:
        result = {"fixed_as_predicted": [], "missed": [], "not_scored": [], "broke": [], "at_risk_held": []}
        for task in entry.get("predicted_fix", []):
            cells = table.get(task, {})
            if arm not in cells or base not in cells:
                result["not_scored"].append(task)
            elif cells[arm][0] > cells[base][0]:
                result["fixed_as_predicted"].append(task)
            else:
                result["missed"].append(task)
        for task in entry.get("at_risk", []):
            cells = table.get(task, {})
            if arm in cells and base in cells:
                result["broke" if cells[arm][0] < cells[base][0] else "at_risk_held"].append(task)
        verdicts[entry["edit"]] = result
    return verdicts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--base", default="base")
    args = parser.parse_args()
    run_dir = AHE_ROOT / "runs" / args.run
    rows = json.loads((run_dir / "scores.json").read_text())
    sets = json.loads((AHE_ROOT / "analysis/sets.json").read_text())
    arms = json.loads((run_dir / "manifest.json").read_text())["arms"]
    table = tally(rows)
    output: dict = {"run": args.run, "arms": {}}
    print(f"{'task':34}" + "".join(f"{arm:>10}" for arm in arms))
    for task in sorted(table):
        cells = table[task]
        mark = "  canary" if task in sets["canaries"] else ""
        print(f"{task:34}" + "".join(f"{cells[arm][0]}/{cells[arm][1]:<8}".rjust(10) for arm in arms) + mark)
    for arm, info in arms.items():
        total = arm_total(rows, arm)
        pairs = [(cells[arm], cells[args.base]) for cells in table.values() if arm in cells and args.base in cells]
        total["net_flips"] = sum(majority(a) and not majority(b) for a, b in pairs) - sum(
            majority(b) and not majority(a) for a, b in pairs)
        total["canaries_broken"] = [task for task in sets["canaries"] if task in table and arm in table[task]
                                    and args.base in table[task] and majority(table[task][args.base])
                                    and not majority(table[task][arm])]
        manifest = Path(info["path"]) / "change_manifest.jsonl"
        entries = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()] if manifest.is_file() else []
        total["edits"] = score_edits(entries, table, arm, args.base)
        output["arms"][arm] = total
        print(f"\n{arm}: {100 * total['pass_rate']:.1f}% ± {100 * total['se']:.1f} ({total['passes']}/{total['graded']}), "
              f"timeouts {total['timeouts']}, wrong {total['wrong']}, mean output {total['tok_out']:,.0f}, "
              f"mean time {total['agent_s'] / 60:.1f} min, net flips {total['net_flips']:+d}, "
              f"canaries broken {total['canaries_broken']}")
        for edit, verdict in total["edits"].items():
            print(f"  {edit}: {json.dumps(verdict)}")
    (run_dir / "change_evaluation.json").write_text(json.dumps(output, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

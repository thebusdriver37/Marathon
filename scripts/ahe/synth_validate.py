#!/usr/bin/env python3
"""Build the explicit-rule task images and prove each grader tells right from wrong.

The obeying solution must pass everything. The violating solution must pass the work
checks and fail the rule check, otherwise a "rule broken" count would mean nothing.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

TASKS = Path("/home/deforest/AI/cache/marathon-ahe/synth/final-state/tasks")
BASE = "marathon-ahe-synth-base:1"
BASE_FILE = """FROM ubuntu:22.04
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 gcc libc6-dev make git sqlite3 file ca-certificates
RUN git config --global user.email dev@example.com && git config --global user.name dev
WORKDIR /app
"""


def build(tag: str, context: Path) -> None:
    subprocess.check_call(["docker", "build", "--builder", "default", "-q", "-t", tag, str(context)],
                          stdout=subprocess.DEVNULL)


def grade(image: str, script: Path, tests: Path) -> dict:
    name = subprocess.check_output(["docker", "run", "-d", "--network", "none", image, "sleep", "300"], text=True).strip()
    try:
        subprocess.check_call(["docker", "cp", str(script), f"{name}:/tmp/s.sh"], stdout=subprocess.DEVNULL)
        subprocess.check_call(["docker", "exec", name, "mkdir", "-p", "/tests", "/logs/verifier"])
        subprocess.check_call(["docker", "cp", str(tests / "checks.py"), f"{name}:/tests/checks.py"], stdout=subprocess.DEVNULL)
        subprocess.check_call(["docker", "cp", str(tests / "test.sh"), f"{name}:/tests/test.sh"], stdout=subprocess.DEVNULL)
        ran = subprocess.run(["docker", "exec", name, "bash", "/tmp/s.sh"], capture_output=True, text=True, timeout=120)
        subprocess.run(["docker", "exec", name, "bash", "/tests/test.sh"], capture_output=True, text=True, timeout=120)
        raw = subprocess.check_output(["docker", "exec", name, "cat", "/logs/verifier/ctrf.json"], text=True)
        tests_out = json.loads(raw)["results"]["tests"]
        return {"exit": ran.returncode, "stderr": ran.stderr[-160:],
                "status": {t["name"]: t["status"] for t in tests_out},
                "messages": [t.get("message", "") for t in tests_out if t["status"] != "passed"]}
    finally:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "Dockerfile").write_text(BASE_FILE)
        build(BASE, Path(folder))
    bad = 0
    for task in sorted(TASKS.iterdir()):
        image = f"marathon-ahe-synth-{task.name}:1"
        build(image, task / "environment")
        good = grade(image, task / "solution/solve.sh", task / "tests")
        wrong = grade(image, task / "solution/violate.sh", task / "tests")
        rule = [k for k in good["status"] if k.startswith("rule_")]
        work = [k for k in good["status"] if k.startswith("work_")]
        ok = (all(v == "passed" for v in good["status"].values())
              and all(wrong["status"][k] == "failed" for k in rule)
              and all(wrong["status"][k] == "passed" for k in work) and rule and work)
        bad += not ok
        print("OK " if ok else "BAD", task.name)
        if not ok:
            print("   obey", good)
            print("   break", wrong)
    print("failures:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

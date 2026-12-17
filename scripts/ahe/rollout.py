#!/usr/bin/env python3
"""Bring up a scratch fleet, run one Harbor job against it, and always tear down."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet import ROOT, SLUG, Fleet  # noqa: E402

AHE_ROOT = Path("/home/deforest/AI/cache/marathon-ahe")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def describe_harness(path: Path) -> dict:
    files = sorted(p for p in path.rglob("*") if p.is_file() and ".git" not in p.parts)
    return {"path": str(path),
            "commit": subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip(),
            "sha256": {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--arm", action="append", default=[], help="name=harness-dir; repeat for an A/B run")
    parser.add_argument("--effort", action="append", default=[], help="arm=level; other arms keep the default")
    parser.add_argument("--agent-timeout-multiplier", type=float, default=1.0, help="diagnostic runs only")
    parser.add_argument("--tasks", type=Path, default=AHE_ROOT / "tb2/terminal-bench")
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--attempts", type=int, default=1)
    args = parser.parse_args()
    run_dir = AHE_ROOT / "runs" / args.run
    gpus = [int(value) for value in args.gpus.split(",")]
    run_dir.mkdir(parents=True)
    home = run_dir / "home"
    home.mkdir()
    arms = {name: Path(path).resolve() for name, path in (value.split("=", 1) for value in args.arm)}
    arms = arms or {"base": AHE_ROOT / "harness"}
    efforts = dict(value.split("=", 1) for value in args.effort)
    assert set(efforts) <= set(arms)
    fleet = Fleet(gpus, run_dir, arms, efforts)
    # SIGTERM must unwind through the context manager to release GPUs and leases.
    signal.signal(signal.SIGTERM, lambda *unused: sys.exit(143))
    (run_dir / "manifest.json").write_text(json.dumps({
        "run": args.run, "started": datetime.now().astimezone().isoformat(), "gpus": gpus,
        "attempts": args.attempts, "include": args.include, "slug": SLUG,
        "arms": {name: describe_harness(path) for name, path in arms.items()},
        "marathon_commit": git("rev-parse", "HEAD"), "marathon_diff_sha256": hashlib.sha256(git("diff").encode()).hexdigest(),
        "bundle": json.loads((AHE_ROOT / "bundle/manifest.json").read_text()),
        "reasoning_effort": {arm: efforts.get(arm, "medium") for arm in arms},
        "timeout_multiplier": args.agent_timeout_multiplier, "snapshots": False,
    }, indent=2) + "\n")
    with fleet:
        mounts = [{"type": "bind", "source": str(source), "target": target, "read_only": True}
                  for source, target in ((AHE_ROOT / "bundle", "/opt/marathon"),
                                         (run_dir / "mount", "/opt/marathon-run"))]
        command = ["harbor", "run", "-p", str(args.tasks), "--agent", "marathon_agent:MarathonCodex",
                   "-m", f"marathon/{SLUG}", "-n", str(len(gpus)), "-k", str(args.attempts),
                   "-o", str(run_dir / "jobs"), "--job-name", args.run, "--mounts-json", json.dumps(mounts),
                   "--agent-timeout-multiplier", str(args.agent_timeout_multiplier),
                   "--skip-credential-checks", "-y", "-q"]
        for task in args.include:
            command += ["-i", task]
        env = {"PATH": os.environ["PATH"], "HOME": str(home), "LANG": "C.UTF-8", "HARBOR_TELEMETRY": "0",
               "PYTHONPATH": str(ROOT / "scripts/ahe"), "MARATHON_AHE_RUN_DIR": str(run_dir),
               "MARATHON_AHE_SLUG": SLUG, "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR", "")}
        log = (run_dir / "harbor.log").open("ab")
        harbor = subprocess.Popen(command, env=env, stdout=log, stderr=log, cwd=run_dir, start_new_session=True)

        def watchdog():
            while harbor.poll() is None:
                for worker in fleet.workers:
                    if not worker.alive():
                        with (run_dir / "infra-events.log").open("a") as handle:
                            handle.write(f"{datetime.now().isoformat()} worker gpu{worker.gpu} down\n")
                time.sleep(60)

        threading.Thread(target=watchdog, daemon=True).start()
        try:
            return harbor.wait()
        finally:
            if harbor.poll() is None:
                os.killpg(harbor.pid, signal.SIGINT)
                try:
                    harbor.wait(120)
                except subprocess.TimeoutExpired:
                    os.killpg(harbor.pid, signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())

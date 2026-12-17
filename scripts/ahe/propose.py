#!/usr/bin/env python3
"""Let the local model propose harness edits from inner-set reports only.

The container has no network and sees only the reports and a private harness
copy. It reaches its scratch router through the same Unix socket as a trial.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fleet import LOCAL_CONFIG, Fleet, SLUG  # noqa: E402

AHE_ROOT = Path("/home/deforest/AI/cache/marathon-ahe")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--image", required=True)
    parser.add_argument("--effort", default="xhigh")
    parser.add_argument("--minutes", type=int, default=40)
    args = parser.parse_args()
    run_dir = AHE_ROOT / "runs" / args.name
    work = run_dir / "work"
    (work / "analysis").mkdir(parents=True)
    shutil.copytree(AHE_ROOT / "analysis/r001", work / "analysis/r001")
    shutil.copy(AHE_ROOT / "analysis/BRIEF.md", work / "BRIEF.md")
    shutil.copytree(AHE_ROOT / "harness", work / "harness", ignore=shutil.ignore_patterns(".git"))
    (work / "codex-home").mkdir()
    (work / "codex-home/config.toml").write_text(LOCAL_CONFIG)
    (work / "run.sh").write_text("")
    fleet = Fleet([args.gpu], run_dir, {"base": AHE_ROOT / "harness"})
    signal.signal(signal.SIGTERM, lambda *unused: sys.exit(143))
    with fleet:
        worker = fleet.workers[0]
        port = worker.ports["base"]
        provider = ('model_providers.marathon-local={ name = "Marathon Local", '
                    f'base_url = "http://127.0.0.1:{port}/v1", wire_api = "responses", '
                    "requires_openai_auth = false, supports_websockets = true, "
                    'env_key = "MARATHON_ROUTER_TOKEN", stream_idle_timeout_ms = 900000 }')
        codex = ["/opt/marathon/bin/codex", "-c", provider, "-c", 'model_provider="marathon-local"',
                 "-c", f"model={json.dumps(SLUG)}", "-c", 'model_catalog_json="/opt/marathon-run/catalog-base.json"',
                 "-c", f"model_reasoning_effort={json.dumps(args.effort)}",
                 "-c", 'web_search="disabled"', "-c", 'sandbox_mode="danger-full-access"',
                 "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json",
                 "--", "Read BRIEF.md in the current directory and do what it says."]
        script = (f"/opt/marathon/bin/mfwd {port} /opt/marathon-run/{port}.sock & "
                  f"exec timeout {args.minutes * 60} {shlex.join(codex)}")
        secret = run_dir / "shared/token.env"
        secret.write_text(f"MARATHON_ROUTER_TOKEN={fleet.token}\n")
        secret.chmod(0o600)
        command = ["docker", "run", "--rm", "--name", f"marathon-ahe-{args.name}", "--network", "none",
                   "--user", f"{os.getuid()}:{os.getgid()}", "--env-file", str(secret),
                   "-e", "CODEX_HOME=/work/codex-home", "-e", "HOME=/work/codex-home",
                   "-e", "MARATHON_LOCAL_ONLY=1", "-e", "MARATHON_RESTORE_THREAD_MODEL=0",
                   "-e", "CODEX_CLI_NAME=marathon", "-e", "CODEX_CLI_INSTANCE=",
                   "-v", f"{AHE_ROOT}/bundle:/opt/marathon:ro", "-v", f"{run_dir}/mount:/opt/marathon-run:ro",
                   "-v", f"{work}:/work", "-w", "/work", "--entrypoint", "/bin/bash", args.image, "-c", script]
        with (run_dir / "proposer.jsonl").open("wb") as log:
            return subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


if __name__ == "__main__":
    raise SystemExit(main())

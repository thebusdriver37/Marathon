"""Harbor agent running the deployed Marathon frontend against a scratch worker.

The class runs on the host inside Harbor; only the commands below enter the task
container. Trial and worker bindings stay here so nothing but /opt/marathon and
the scratch router's run-scoped token reaches a task.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import shlex
import urllib.request
from pathlib import Path

from common import LOCAL_CONFIG, claim_arm
from harbor.agents.installed.codex import Codex
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

MOUNT = "/opt/marathon"


class MarathonCodex(Codex):
    @staticmethod
    def name() -> str:
        return "marathon-codex"

    @classmethod
    def check_model_credentials(cls, connection, *, kwargs, env, explicit_env=None):
        return None

    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(environment, command=f"test -x {MOUNT}/bin/codex")

    async def _acquire(self) -> tuple[dict, dict, object]:
        fleet = json.loads((Path(os.environ["MARATHON_AHE_RUN_DIR"]) / "shared/fleet.json").read_text())
        locks = Path(os.environ["MARATHON_AHE_RUN_DIR"]) / "shared/locks"
        locks.mkdir(exist_ok=True)
        while True:
            for worker in fleet["workers"]:
                handle = (locks / f"gpu{worker['gpu']}.lock").open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fleet, worker, handle
                except BlockingIOError:
                    handle.close()
            await asyncio.sleep(1)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        fleet, worker, lock = await self._acquire()
        try:
            trial = re.sub(r"[^A-Za-z0-9_.-]+", "-", self.logs_dir.parent.name)
            shared = Path(os.environ["MARATHON_AHE_RUN_DIR"]) / "shared"
            arm = claim_arm(shared, trial.split("__")[0], fleet["arms"])
            port = worker["ports"][arm]
            request = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers={
                "Authorization": f"Bearer {fleet['token']}", "X-Marathon-Trial": trial})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            await asyncio.to_thread(lambda: opener.open(request, timeout=10).read())
            (self.logs_dir / "worker.json").write_text(json.dumps({"gpu": worker["gpu"], "trial": trial, "arm": arm}))
            home = "/logs/agent"
            provider = (
                'model_providers.marathon-local={ name = "Marathon Local", '
                f'base_url = "http://127.0.0.1:{port}/v1", wire_api = "responses", '
                "requires_openai_auth = false, supports_websockets = true, "
                'env_key = "MARATHON_ROUTER_TOKEN", stream_idle_timeout_ms = 900000 }'
            )
            arguments = [
                f"{MOUNT}/bin/codex", "-c", provider, "-c", 'model_provider="marathon-local"',
                "-c", f"model={json.dumps(os.environ['MARATHON_AHE_SLUG'])}",
                "-c", f"model_catalog_json={json.dumps(f"{MOUNT}-run/catalog-{arm}.json")}",
                *(["-c", f"model_reasoning_effort={json.dumps(fleet['efforts'][arm])}"] if arm in fleet["efforts"] else []),
                "-c", 'web_search="cached"', "-c", 'sandbox_mode="danger-full-access"',
                "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json",
                "--", instruction,
            ]
            await self.exec_as_agent(environment, command=f"mkdir -p {home} && cat > {home}/config.toml <<'EOF'\n{LOCAL_CONFIG}EOF")
            await self.exec_as_agent(
                environment,
                command=(
                    f"{MOUNT}/bin/mfwd {port} {MOUNT}-run/{port}.sock & FWD=$!; "
                    f"{shlex.join(arguments)} > {home}/{self._OUTPUT_FILENAME} 2>&1 </dev/null; "
                    "STATUS=$?; kill $FWD 2>/dev/null; exit $STATUS"
                ),
                env={
                    "CODEX_HOME": home, "MARATHON_ROUTER_TOKEN": fleet["token"],
                    "MARATHON_LOCAL_ONLY": "1", "MARATHON_RESTORE_THREAD_MODEL": "0",
                    "CODEX_CLI_NAME": "marathon", "CODEX_CLI_INSTANCE": "",
                    "PATH": f"/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:{MOUNT}/bin",
                },
            )
        finally:
            lock.close()

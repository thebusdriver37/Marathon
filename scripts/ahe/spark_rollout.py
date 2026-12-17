#!/usr/bin/env python3
"""Run rollout.py against the model already serving on the DGX Spark.

The Spark is one shared endpoint, so there is no container, GPU lease or restart
here: only a scratch router per arm, reached through the existing SSH tunnel.
Trials run one at a time. Marathon never loads, swaps or stops the Spark model.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fleet  # noqa: E402
import rollout  # noqa: E402

TARGET = "http://127.0.0.1:18088"
MODEL = "Qwen3.8-Flash-Next"
SLUG = "qwen3.8-flash-next-spark"
PLACEHOLDER_GPU = 9
LEVELS = [
    {"effort": "medium", "description": "Balanced reasoning for coding work."},
    {"effort": "xhigh", "description": "Extended reasoning for difficult tasks."},
]


def loaded_models() -> list[str]:
    return [entry["model"] for entry in fleet.http_json(f"{TARGET}/running", timeout=15)["running"]]


class SparkWorker(fleet.Worker):
    def __init__(self, gpu, run_dir, arms, token, trace_dir):
        super().__init__(gpu, run_dir, arms, token, trace_dir)
        self.name = "marathon-ahe-spark"

    def launch_backend(self) -> None:
        if loaded_models() != [MODEL]:
            raise RuntimeError(f"Spark is not serving {MODEL} alone; refusing to swap it")

    def wait_backend(self, timeout: float = 420) -> None:
        pass

    def launch_router(self, arm: str) -> None:
        state = self.dir / "router" / arm
        port = self.ports[arm]
        (state / "state").mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ["PATH"], "HOME": str(state), "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(fleet.ROOT),
            "MARATHON_ROUTER_TOKEN": self.token, "MARATHON_INSTANCE": self.name,
            "MARATHON_AI_ROOT": "/home/deforest/AI", "MARATHON_MODELS_DIR": "/home/deforest/AI/models",
            "MARATHON_MODEL_PATH": str(state / "external-model"),
            "MARATHON_MODEL_SLUG": SLUG, "MARATHON_MODEL_DISPLAY_NAME": "Qwen 3.8 Flash Next",
            "MARATHON_MODEL_DESCRIPTION": "Qwen 3.8 Flash Next on the Spark via Marathon",
            "MARATHON_MODEL_CONTEXT": "262144", "MARATHON_MODEL_AUTO_COMPACT_TOKEN_LIMIT": "229376",
            "MARATHON_MODEL_TRUNCATION_LIMIT": "221184", "MARATHON_MODEL_PORT": str(self.backend_port),
            "MARATHON_MODEL_TARGET": TARGET, "MARATHON_BACKEND_MODEL_ID": MODEL,
            "MARATHON_BACKEND_SLOT_API": "0", "MARATHON_MODEL_EXTERNAL": "1",
            "MARATHON_MODEL_PARALLEL_TOOL_CALLS": "0", "MARATHON_MODEL_INPUT_MODALITIES": "text,image",
            "MARATHON_MODEL_REASONING_LEVELS": json.dumps(LEVELS, separators=(",", ":")),
            "MARATHON_MODEL_DEFAULT_REASONING_LEVEL": "medium",
            "MARATHON_MODEL_TOOL_THINKING_BUDGET_TOKENS": "2048", "MARATHON_MODEL_TEMPERATURE": "1.0",
            "MARATHON_MODEL_READY_TIMEOUT_SECONDS": "60", "MARATHON_SLOT_SNAPSHOTS_ENABLED": "0",
            "MARATHON_HARNESS_DIR": str(self.arms[arm]), "MARATHON_TRACE_DIR": str(self.trace_dir),
        }
        log = (self.dir / f"router-{arm}.log").open("ab")
        router = self.routers[arm] = subprocess.Popen(
            [str(fleet.PYTHON), str(fleet.ROOT / "scripts/routers/codex_local_router.py"), "--host", "127.0.0.1",
             "--port", str(port), "--default-model", SLUG, "--state-dir", str(state / "state"),
             "--log-dir", str(state)],
            env=env, stdout=log, stderr=log, cwd=fleet.ROOT, start_new_session=True)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                fleet.http_json(f"http://127.0.0.1:{port}/health", self.token)
                fleet.socket_forwarder(port, self.run_dir / "mount" / f"{port}.sock")
                return
            except OSError:
                if router.poll() is not None:
                    raise RuntimeError(f"router {arm} exited; see {self.dir}/router-{arm}.log")
                time.sleep(0.5)
        raise RuntimeError(f"router {arm} did not start")

    def alive(self) -> bool:
        try:
            serving = loaded_models() == [MODEL]
        except OSError:
            serving = False
        return serving and all(router.poll() is None for router in self.routers.values())


def main() -> int:
    fleet.Worker = SparkWorker
    rollout.SLUG = SLUG
    return rollout.main()


if __name__ == "__main__":
    if "--gpus" not in sys.argv:
        sys.argv += ["--gpus", str(PLACEHOLDER_GPU)]
    raise SystemExit(main())

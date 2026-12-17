"""Scratch inference fleet for benchmark rollouts: one isolated worker per GPU.

Each worker copies the production broker command with private slots, so the
broker, its configuration, and live Marathon sessions stay untouched. Pool leases
keep Marathon launches off GPUs 1-3; GPU 0 is outside that pool and is guarded by
the same physical occupancy check.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LOCAL_CONFIG  # noqa: E402,F401
from marathon_app.catalog import Backend  # noqa: E402
from marathon_app.pool import acquire_pool_worker, release_pool_worker  # noqa: E402

BROKER_CONFIG = Path("/home/deforest/Documents/DEV/gpu-control/llama-swap/config.yaml")
TEMPLATE = "marathon-qwen3.8-27b-uncensored-1"
IMAGE = "sha256:8ac2e9bcd61aae5769c9f87ffe25ff7edbfefb2a8a0157e112d8da944775f4ff"
SLUG = "qwen3.8-27b-iq4-xs"
BACKEND_ALIAS = "qwen3.8-27b-uncensored"
PYTHON = Path("/home/deforest/Documents/DEV/Marathon/.marathon/venv/bin/python3")
LEVELS = [
    {"effort": "none", "description": "Disable reasoning for direct responses."},
    {"effort": "low", "description": "Fast, focused reasoning for straightforward tasks."},
    {"effort": "medium", "description": "Balanced reasoning for most coding work."},
    {"effort": "xhigh", "description": "Deep reasoning for difficult tasks and careful validation."},
]


def http_json(url: str, token: str | None = None, headers: dict | None = None, timeout: float = 10):
    request = urllib.request.Request(url, headers={
        **({"Authorization": f"Bearer {token}"} if token else {}), **(headers or {})})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def socket_forwarder(port: int, path: Path) -> threading.Thread:
    """Bytes only: the router must still see its own loopback address and Host."""

    async def pipe(reader, writer):
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    async def connection(reader, writer):
        try:
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            writer.close()
            return
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    async def serve():
        server = await asyncio.start_unix_server(connection, str(path))
        path.chmod(0o666)  # Task images may run as any user.
        async with server:
            await server.serve_forever()

    thread = threading.Thread(target=lambda: asyncio.run(serve()), daemon=True)
    thread.start()
    return thread


class Worker:
    def __init__(self, gpu: int, run_dir: Path, arms: dict[str, Path], token: str, trace_dir: Path):
        self.gpu, self.run_dir, self.arms, self.token, self.trace_dir = gpu, run_dir, arms, token, trace_dir
        self.name = f"marathon-ahe-gpu{gpu}"
        self.backend_port = 19301 + gpu
        # One router per arm shares this backend; the GPU lock lets one trial use it at a time.
        self.ports = {arm: 18301 + gpu + 100 * position for position, arm in enumerate(arms)}
        self.dir = run_dir / "fleet" / f"gpu{gpu}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lease = None
        self.routers: dict[str, subprocess.Popen] = {}

    def backend_argv(self, argv: list[str]) -> list[str]:
        """Subclasses swap the checkpoint here; the default keeps the production command."""
        return argv

    def launch_backend(self) -> None:
        used = int(subprocess.check_output(["nvidia-smi", "-i", str(self.gpu), "--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits"], text=True))
        if used > 100:
            raise RuntimeError(f"GPU {self.gpu} is occupied ({used} MiB)")
        if self.gpu != 0:
            backend = Backend(id="llama-swap-qwen3.8-uncensored-pool", display_name="AHE rollout", server=None,
                              pool_models=(f"marathon-qwen3.8-27b-uncensored-{self.gpu}",),
                              identity_config=BROKER_CONFIG, pool_min_free_vram_mib=23500)
            self.lease, _ = acquire_pool_worker(backend, Path(f"/run/user/{os.getuid()}/marathon"), self.name)
        entry = yaml.safe_load(BROKER_CONFIG.read_text())["models"][TEMPLATE]
        command = entry["cmd"].replace("${MODEL_ID}", self.name).replace("${PORT}", str(self.backend_port))
        command = command.replace("${gpu}", str(self.gpu))
        argv = shlex.split(command)
        assert argv[:2] == ["docker", "run"] and IMAGE in argv
        argv[argv.index("--name") + 1] = self.name
        slots = self.dir / "slots"
        slots.mkdir(exist_ok=True)
        argv = [str(slots) + ":/cache" if value.endswith(":/cache") else value for value in argv]
        argv.remove("--rm")
        argv[2:2] = ["--detach"]
        argv = self.backend_argv(argv)
        (self.dir / "backend-argv.json").write_text(json.dumps(argv, indent=2))
        subprocess.check_call(argv, stdout=subprocess.DEVNULL)

    def wait_backend(self, timeout: float = 420) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if http_json(f"http://127.0.0.1:{self.backend_port}/health").get("status") == "ok":
                    return
            except OSError:
                time.sleep(2)
        raise RuntimeError(f"{self.name} did not become healthy")

    def launch_routers(self) -> None:
        for arm in self.arms:
            self.launch_router(arm)

    def launch_router(self, arm: str) -> None:
        state = self.dir / "router" / arm
        port = self.ports[arm]
        (state / "state").mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ["PATH"], "HOME": str(state), "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT),
            "MARATHON_ROUTER_TOKEN": self.token, "MARATHON_INSTANCE": self.name,
            "MARATHON_AI_ROOT": "/home/deforest/AI", "MARATHON_MODELS_DIR": "/home/deforest/AI/models",
            "MARATHON_MODEL_PATH": "/home/deforest/AI/models/gguf/swift-qwen3.8-27b-uncensored-merge/"
                                   "Swift-Qwen3.8-27B-Uncensored-Merge-IQ4_XS.gguf",
            "MARATHON_MODEL_SLUG": SLUG, "MARATHON_MODEL_DISPLAY_NAME": "Qwen 3.8 27B",
            "MARATHON_MODEL_DESCRIPTION": "Qwen 3.8 27B via Marathon",
            "MARATHON_MODEL_CONTEXT": "196000", "MARATHON_MODEL_AUTO_COMPACT_TOKEN_LIMIT": "171500",
            "MARATHON_MODEL_TRUNCATION_LIMIT": "163308", "MARATHON_MODEL_PORT": str(self.backend_port),
            "MARATHON_MODEL_TARGET": f"http://127.0.0.1:{self.backend_port}",
            "MARATHON_BACKEND_MODEL_ID": BACKEND_ALIAS, "MARATHON_BACKEND_SLOT_API": "1",
            "MARATHON_BACKEND_CACHE_ID": f"ahe-{self.name}", "MARATHON_MODEL_EXTERNAL": "1",
            "MARATHON_MODEL_PARALLEL_TOOL_CALLS": "0", "MARATHON_MODEL_INPUT_MODALITIES": "text,image",
            "MARATHON_MODEL_REASONING_LEVELS": json.dumps(LEVELS, separators=(",", ":")),
            "MARATHON_MODEL_DEFAULT_REASONING_LEVEL": "medium",
            "MARATHON_MODEL_TOOL_THINKING_BUDGET_TOKENS": "2048", "MARATHON_MODEL_TEMPERATURE": "1.0",
            "MARATHON_MODEL_READY_TIMEOUT_SECONDS": "360",
            "MARATHON_SLOT_SAVE_ROOT": str(self.dir / "slots"),
            "MARATHON_SLOT_CACHE_BUDGET_ROOT": str(self.dir / "slots"),
            # One trial owns the worker, so nothing can evict the slot it would restore.
            "MARATHON_SLOT_SNAPSHOTS_ENABLED": "0",
            "MARATHON_HARNESS_DIR": str(self.arms[arm]), "MARATHON_TRACE_DIR": str(self.trace_dir),
        }
        log = (self.dir / f"router-{arm}.log").open("ab")
        router = self.routers[arm] = subprocess.Popen(
            [str(PYTHON), str(ROOT / "scripts/routers/codex_local_router.py"), "--host", "127.0.0.1",
             "--port", str(port), "--default-model", SLUG, "--state-dir", str(state / "state"),
             "--log-dir", str(state)],
            env=env, stdout=log, stderr=log, cwd=ROOT, start_new_session=True)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                http_json(f"http://127.0.0.1:{port}/health", self.token)
                socket_forwarder(port, self.run_dir / "mount" / f"{port}.sock")
                return
            except OSError:
                if router.poll() is not None:
                    raise RuntimeError(f"router {arm} for GPU {self.gpu} exited; see {self.dir}/router-{arm}.log")
                time.sleep(0.5)
        raise RuntimeError(f"router for GPU {self.gpu} did not start")

    def alive(self) -> bool:
        running = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name],
                                 capture_output=True, text=True).stdout.strip()
        return running == "true" and len(self.routers) == len(self.arms) and all(
            router.poll() is None for router in self.routers.values())

    def close(self) -> None:
        for router in self.routers.values():
            if router.poll() is None:
                router.terminate()
                try:
                    router.wait(20)
                except subprocess.TimeoutExpired:
                    router.kill()
        logs = self.dir / "backend.log"
        with logs.open("wb") as handle:
            subprocess.run(["docker", "logs", self.name], stdout=handle, stderr=subprocess.STDOUT)
        subprocess.run(["docker", "rm", "-f", self.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if self.lease is not None:
            release_pool_worker(self.lease)


class Fleet:
    def __init__(self, gpus: list[int], run_dir: Path, arms: dict[str, Path], efforts: dict[str, str] | None = None):
        self.run_dir, self.token, self.arms, self.efforts = run_dir, secrets.token_urlsafe(32), arms, efforts or {}
        self.trace_dir = run_dir / "traces"
        self.workers = [Worker(gpu, run_dir, arms, self.token, self.trace_dir) for gpu in gpus]

    def __enter__(self) -> "Fleet":
        try:
            # Everything under mount/ is visible to tasks; credentials stay in shared/.
            (self.run_dir / "mount").mkdir(exist_ok=True)
            (self.run_dir / "mount").chmod(0o755)
            for worker in self.workers:
                worker.launch_backend()
            threads = [threading.Thread(target=worker.wait_backend) for worker in self.workers]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            for worker in self.workers:
                worker.wait_backend(5)
                worker.launch_routers()
            shared = self.run_dir / "shared"
            shared.mkdir(exist_ok=True)
            # Codex sends the catalog's base_instructions, so each arm needs its own copy.
            for arm in self.arms:
                catalog = http_json(f"http://127.0.0.1:{self.workers[0].ports[arm]}/v1/models", self.token)
                (self.run_dir / "mount" / f"catalog-{arm}.json").write_text(json.dumps(catalog, indent=2) + "\n")
            (shared / "fleet.json").write_text(json.dumps({"token": self.token, "arms": list(self.arms), "efforts": self.efforts, "workers": [
                {"gpu": w.gpu, "ports": w.ports, "container": w.name} for w in self.workers]}, indent=2))
            (shared / "fleet.json").chmod(0o600)
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for worker in self.workers:
            worker.close()

    def __exit__(self, *unused) -> None:
        self.close()

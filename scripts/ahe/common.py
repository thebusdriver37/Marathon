"""Standard-library helpers shared by the host tools and Harbor's agent process."""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path

LOCAL_CONFIG = """check_for_update_on_startup = false
cli_auth_credentials_store = "file"
[analytics]
enabled = false
[feedback]
enabled = false
[otel]
exporter = "none"
trace_exporter = "none"
metrics_exporter = "none"
[features]
apps = false
plugins = false
remote_plugin = false
tool_suggest = false
recommended_plugins = false
hooks = false
plugin_hooks = false
[tools.update_plan]
enabled = true
"""


def arm_order(task: str, arms: list[str]) -> list[str]:
    """A stable per-task order, so no arm always runs first on every task."""
    return sorted(arms, key=lambda arm: hashlib.sha256(f"{task}\0{arm}".encode()).hexdigest())


def claim_arm(shared: Path, task: str, arms: list[str]) -> str:
    """Hand out arms in rotation per task; k attempts stay balanced across arms."""
    with (shared / "arm-claims.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = shared / "arm-claims.json"
        claims = json.loads(path.read_text()) if path.is_file() else {}
        count = claims.get(task, 0)
        claims[task] = count + 1
        path.write_text(json.dumps(claims))
    order = arm_order(task, arms)
    return order[count % len(order)]

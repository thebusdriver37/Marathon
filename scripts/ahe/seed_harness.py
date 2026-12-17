#!/usr/bin/env python3
"""Write a harness directory that reproduces production Marathon byte for byte."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "routers")]
PRODUCTION_PROMPT = Path("/home/deforest/Documents/DEV/Marathon/codex/codex-rs/models-manager/prompt.md")


def main() -> None:
    import codex_local_router as router

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", type=Path, default=PRODUCTION_PROMPT)
    args = parser.parse_args()
    (args.output / "recovery").mkdir(parents=True)
    files = {
        "system_prompt.md": args.prompt.read_text(encoding="utf-8"),
        "runtime.md": "",
        "memory.md": "",
        "recovery/stalled.md": router.STALLED_RECOVERY_TEXT + "\n",
        "recovery/stalled_final.md": router.STALLED_FINAL_RECOVERY_TEXT + "\n",
        "recovery/tool_protocol.md": router.TOOL_PROTOCOL_RECOVERY_TEXT + "\n",
    }
    for name, text in files.items():
        (args.output / name).write_text(text, encoding="utf-8")
    subprocess.check_call(["git", "init", "-q", str(args.output)])
    subprocess.check_call(["git", "-C", str(args.output), "add", "."])
    subprocess.check_call(["git", "-C", str(args.output), "-c", "user.name=marathon-ahe",
                           "-c", "user.email=ahe@localhost", "commit", "-q", "-m", "h-000 seed"])
    subprocess.check_call(["git", "-C", str(args.output), "tag", "h-000"])


if __name__ == "__main__":
    main()

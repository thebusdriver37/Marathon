#!/usr/bin/env python3
"""Run rollout.py with the scratch stock 27B checkpoint in place of the deployed merge."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fleet  # noqa: E402
import rollout  # noqa: E402

FOLDER = Path("/home/deforest/AI/cache/marathon-ahe/models")
NAME = "Qwen3.8-27B-stock-IQ4_XS.gguf"


class StockWorker(fleet.Worker):
    def backend_argv(self, argv: list[str]) -> list[str]:
        argv = list(argv)
        argv[argv.index("--model") + 1] = f"/stock/{NAME}"
        at = argv.index("--volume")
        argv[at:at] = ["--volume", f"{FOLDER}:/stock:ro"]
        return argv


if __name__ == "__main__":
    fleet.Worker = StockWorker
    raise SystemExit(rollout.main())

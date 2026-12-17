#!/usr/bin/env python3
"""Build a portable /opt/marathon tree so the real frontend runs in any task image.

The deployed Codex is dynamically linked against the host's glibc and OpenSSL.
Patching a copy's interpreter and RPATH confines those libraries to the frontend:
LD_LIBRARY_PATH would leak them into every shell command the agent runs.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

MOUNT = "/opt/marathon"
TOOLS = {"codex": Path.home() / ".local/share/marathon/bin/codex", "rg": Path("/usr/bin/rg")}


def shared_libraries(binary: Path) -> dict[str, Path]:
    output = subprocess.check_output(["ldd", str(binary)], text=True)
    found = {}
    for line in output.splitlines():
        match = re.search(r"(\S+) => (/\S+)", line) or re.search(r"^\s*(/\S+) \(0x", line)
        if match:
            path = Path(match.group(match.lastindex))
            found[path.name] = path
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bin_dir, lib_dir = args.output / "bin", args.output / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir()
    patchelf = ["uvx", "--from", "patchelf", "patchelf"]
    for name, source in TOOLS.items():
        target = bin_dir / name
        shutil.copy2(source.resolve(), target)
        for library in shared_libraries(source.resolve()).values():
            shutil.copy2(library.resolve(), lib_dir / library.name)
        subprocess.check_call([*patchelf, "--set-interpreter", f"{MOUNT}/lib/ld-linux-x86-64.so.2",
                               "--force-rpath", "--set-rpath", f"{MOUNT}/lib", str(target)])
    source = Path(__file__).with_name("mfwd.c")
    subprocess.check_call(["gcc", "-static", "-O2", "-o", str(bin_dir / "mfwd"), str(source)])
    (args.output / "manifest.json").write_text(json.dumps({
        "codex_sha256": hashlib.sha256(TOOLS["codex"].resolve().read_bytes()).hexdigest(),
        "mount": MOUNT,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

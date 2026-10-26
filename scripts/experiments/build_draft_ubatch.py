#!/usr/bin/env python3
"""Build the draft-only microbatch experiment against its qualified runtime ABI.

Use only with the image pinned in draft_runtime_study.py. This is an experimental
adapter, not a portable llama.cpp plugin. Build artifacts stay outside the repo.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HEADER_SHA256 = '3d1b18eda626c1b9ecf5bda0798e65b974a8f70f30d56726610633a980cb4160'
IMAGE = 'sha256:8af4fa77e493f6765b7c66d4f6cbfb673e0add0919b470c11526e08d54365e04'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.runtime_source.resolve(strict=True)
    output = args.output.resolve()
    root = Path(__file__).resolve().parents[2]
    if output.is_relative_to(root) or output.exists() or output.with_suffix('.json').exists():
        parser.error('Choose a new output path outside the repository')
    if sha(source / 'include/llama.h') != HEADER_SHA256:
        parser.error('Runtime header ABI differs from the qualified pinned image')
    adapter = Path(__file__).with_name('draft_ubatch_preload.cpp')
    command = ['g++', '-O2', '-std=c++17', '-shared', '-fPIC', '-Wall', '-Wextra', '-Werror',
               '-I' + str(source / 'include'), '-I' + str(source / 'ggml/include'),
               str(adapter), '-ldl', '-o', str(output)]
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    manifest = dict(image=IMAGE, header_sha256=HEADER_SHA256, source_sha256=sha(adapter),
                    output_sha256=sha(output), command=command,
                    compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0])
    output.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

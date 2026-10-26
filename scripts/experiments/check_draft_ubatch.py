#!/usr/bin/env python3
"""Exercise the actual LD_PRELOAD adapter against a fake runtime with the same ABI.

Checks target isolation, preservation of every other parameter, and fail-closed
validation. No model, GPU, conversation, or live service is accessed.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile

from build_draft_ubatch import HEADER_SHA256, sha

FAKE = r'''
#include "llama.h"
#include <cstdio>
#include <cstdlib>
static llama_context_params observed;
extern "C" llama_context *llama_init_from_model(llama_model *, llama_context_params p) {
    observed = p;
    return reinterpret_cast<llama_context *>(42);
}
extern "C" llama_context_params received() { return observed; }
extern "C" int32_t llama_model_meta_val_str(const llama_model *, const char *, char *buf, size_t n) {
    return std::snprintf(buf, n, "%s", std::getenv("FAKE_ARCH"));
}
'''
DRIVER = r'''
#include "llama.h"
#include <cstdlib>
#include <cstring>
extern "C" llama_context_params received();
int main() {
    llama_context_params p;
    std::memset(&p, 0, sizeof(p));
    p.n_ctx = 196000; p.n_batch = 1024; p.n_ubatch = 256; p.n_seq_max = 1;
    p.n_outputs_max = std::atoi(std::getenv("OUTPUTS")); p.n_threads = 5; p.n_threads_batch = 6;
    auto result = llama_init_from_model(nullptr, p);
    auto actual = received();
    p.n_ubatch = std::atoi(std::getenv("EXPECTED"));
    return result != reinterpret_cast<llama_context *>(42) || std::memcmp(&actual, &p, sizeof(p));
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-source', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.runtime_source.resolve(strict=True)
    library = args.library.resolve(strict=True)
    if sha(source / 'include/llama.h') != HEADER_SHA256:
        parser.error('Unexpected runtime header ABI')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    checks = [('qwen3next', '64', 256, 9, True), ('qwen3next', 'bad', 256, 9, True),
              ('dflash', None, 256, 9, True), ('dflash', '64', 64, 9, True),
              ('dflash', '512', 256, 9, True), ('dflash', '0', 256, 9, False),
              ('dflash', '-1', 256, 9, False), ('dflash', 'bad', 256, 9, False),
              ('dflash', '8', 256, 9, False), ('dflash', '2048', 256, 9, False),
              ('dflash', '64', 256, 128, False), ('other_drafter', '64', 256, 9, True)]
    rows = []
    with tempfile.TemporaryDirectory(prefix='marathon-draft-abi-') as directory:
        root = Path(directory)
        (root / 'fake.cpp').write_text(FAKE)
        (root / 'driver.cpp').write_text(DRIVER)
        flags = ['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                 '-I' + str(source / 'include'), '-I' + str(source / 'ggml/include')]
        subprocess.run(flags + ['-shared', '-fPIC', str(root / 'fake.cpp'), '-o', str(root / 'libfake.so')], check=True)
        subprocess.run(flags + [str(root / 'driver.cpp'), '-L' + str(root), '-lfake',
                               '-Wl,-rpath,' + str(root), '-o', str(root / 'driver')], check=True)
        for arch, value, expected, outputs, success in checks:
            env = dict(os.environ, LD_PRELOAD=str(library), FAKE_ARCH=arch, EXPECTED=str(expected), OUTPUTS=str(outputs))
            env.pop('MARATHON_DFLASH_UBATCH', None)
            if value is not None:
                env['MARATHON_DFLASH_UBATCH'] = value
            result = subprocess.run([str(root / 'driver')], env=env, capture_output=True, text=True)
            passed = result.returncode == (0 if success else -6)
            rows.append(dict(architecture=arch, setting=value, expected_ubatch=expected,
                             outputs_max=outputs, expected_success=success, exit_code=result.returncode, passed=passed))
    args.output.write_text(json.dumps(dict(header_sha256=HEADER_SHA256, library_sha256=sha(library), checks=rows), indent=2) + '\n')
    if not all(r['passed'] for r in rows):
        raise SystemExit('Adapter checks failed; see report')
    print(f'Passed {len(rows)} adapter checks')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Build an ABI-pinned sampler experiment without modifying runtime sources."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

EXPECTED = {
    'include/llama.h': '3d1b18eda626c1b9ecf5bda0798e65b974a8f70f30d56726610633a980cb4160',
    'common/common.h': '2d189832492ca9899e2035ad7e7aaef8e2893726ae5ebf880462ed249c23f87f',
    'common/sampling.cpp': 'f23f8d663932bfd73abac1bd5e99055fc6efb07e21ef27dd7e25af2f2da40bff',
}
LIBRARY_HASH = 'babcd972837a139e1a0e848a2cb56e32dccab168a20583396c834fe7f74fb5c6'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-source', type=Path, required=True)
    p.add_argument('--runtime-library', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--topk-only', action='store_true')
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    if a.output_dir.resolve().is_relative_to(here.parents[1]) or a.output_dir.exists():
        p.error('Choose a new artifact directory outside the repository')
    for relative, expected in EXPECTED.items():
        if sha(a.runtime_source / relative) != expected:
            p.error('Unqualified runtime source: ' + relative)
    if sha(a.runtime_library) != LIBRARY_HASH:
        p.error('Unqualified runtime library')
    a.output_dir.mkdir(parents=True)
    inputs = [str(here / 'fast_topk_preload.cpp')]
    exports = ['llama_sampler_init_top_k']
    if not a.topk_only:
        source = (a.runtime_source / 'common/sampling.cpp').read_text()
        old = '''            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }'''
        if source.count(old) != 1:
            p.error('Dense logits loop changed')
        source = '#include "fast_logits.h"\n#include <cstdio>\n' + source.replace(old, '            marathon_logits_fill(cur.data(), logits, n_vocab);')
        signature = 'llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {'
        source = source.replace(signature, signature + '\n    static const bool notified = (std::fputs("fast-sampling: vector logits fill active; grammar unchanged\\n", stderr), true);\n    (void) notified;')
        source += '\nstatic_assert(sizeof(common_sampler) == 632);\nstatic_assert(offsetof(common_sampler, cur) == 568);\nstatic_assert(offsetof(common_sampler, cur_p) == 592);\n'
        generated = a.output_dir / 'sampling-vector.cpp'
        generated.write_text(source)
        inputs.append(str(generated))
        exports.append('_Z21common_sampler_sampleP14common_samplerP13llama_contextib')
    versions = a.output_dir / 'exports.map'
    versions.write_text('{ global: ' + '; '.join(exports) + '; local: *; };\n')
    output = a.output_dir / 'libfast-sampling.so'
    command = ['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-ffunction-sections', '-fdata-sections',
               '-Wall', '-Wextra', '-Werror', '-Wno-invalid-offsetof',
               '-I' + str(here), '-I' + str(a.runtime_source / 'include'),
               '-I' + str(a.runtime_source / 'ggml/include'), '-I' + str(a.runtime_source / 'common'),
               *inputs, '-ldl', '-Wl,--gc-sections', '-Wl,--version-script=' + str(versions), '-o', str(output)]
    subprocess.run(command, check=True)
    manifest = dict(image='sha256:d7934e214a6604aa22ed564e454d8be70e3e79c9c8d40b5f46151398c396921a',
        source_hashes=EXPECTED, runtime_library_sha256=LIBRARY_HASH, output_sha256=sha(output),
        adapter_sources={name: sha(here / name) for name in ['fast_topk.h', 'fast_topk_preload.cpp', 'fast_logits.h']},
        topk_only=a.topk_only, command=command,
        compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0])
    (a.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

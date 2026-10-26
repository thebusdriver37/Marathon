#!/usr/bin/env python3
"""Run the existing isolated, synthetic Marathon coding trials on a draft profile.

Requires the gpu-control benchmark harness. The frontend and graders run in
separate bubblewrap namespaces with fresh homes and no private user data.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import signal
import subprocess
import time

from draft_runtime_study import ScratchWorker, PROFILES, dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile', choices=list(PROFILES), required=True)
    parser.add_argument('--preload', type=Path)
    parser.add_argument('--seed', type=int, default=424242)
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--phase-timeout', type=int, default=180)
    parser.add_argument('--quality', action='store_true', help='Also run the independent JSON/code/tool quality fixtures')
    parser.add_argument('--harness-dir', type=Path,
                        default=Path('/home/deforest/Documents/DEV/gpu-control/benchmarks'))
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('isolated_short_agent', args.harness_dir / 'qwen38-short-agentic-ab.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.gpu = 3
    args.label = args.profile
    args.cases = ['cache', 'orders']
    args.stages = 2
    args.context = PROFILES[args.profile]['context']
    args.tool_thinking_budget = 2048
    worker = ScratchWorker(args.output, PROFILES[args.profile], preload=args.preload,
                           alias='runtime-study', sampling={'seed': args.seed, 'temp': args.temperature,
                                                           'top-p': .95, 'top-k': 20})
    agent = module.ShortAgent(worker, args)
    def interrupt(*unused):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    try:
        worker.launch()
        worker.http('/completion', dict(prompt='Write the numbers 1 through 20 separated by spaces.',
                                       n_predict=64, temperature=0, cache_prompt=False))
        hashes = {name: hashlib.sha256((args.harness_dir / name).read_bytes()).hexdigest()
                  for name in ['qwen38-short-agentic-ab.py', 'qwen38-agentic-ab.py']}
        dump(worker.out / 'agentic-protocol.json', dict(
            profile=worker.profile, seed=args.seed, temperature=args.temperature,
            top_p=.95, top_k=20, tool_thinking_budget=2048, phase_timeout=args.phase_timeout,
            cases=args.cases, stages=args.stages, harness_sha256=hashes,
            frontend_sha256=hashlib.sha256(module.base.BINARY.read_bytes()).hexdigest(),
            marathon_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=module.base.MARATHON, text=True).strip(),
            scope='Two synthetic projects, two turns each; real Marathon frontend/router; independent sandboxed graders'))
        agent.run()
        if args.quality:
            from speculation_quality_cases import cases, check
            quality = worker.out / 'quality'
            quality.mkdir()
            rows = []
            for temperature, seed in [(0, 6100), (.7, 6101)]:
                for case in cases():
                    body = dict(model='runtime-study', messages=[dict(role='user', content=case['prompt'])],
                                max_tokens=1536, temperature=temperature, seed=seed, top_p=.95,
                                cache_prompt=False, chat_template_kwargs={'enable_thinking': False})
                    if 'tools' in case:
                        body.update(tools=case['tools'], tool_choice='required')
                    stem = case['id'] + '-' + str(seed)
                    dump(quality / (stem + '-request.json'), body)
                    started = time.perf_counter()
                    response = worker.http('/v1/chat/completions', body)
                    dump(quality / (stem + '-response.json'), response)
                    choice = response['choices'][0]
                    row = dict(case=case['id'], temperature=temperature, seed=seed,
                               passed=check(case, choice['message']), finish_reason=choice['finish_reason'],
                               wall_ms=(time.perf_counter() - started) * 1000, timings=response.get('timings'))
                    rows.append(row)
                    dump(quality / 'summary.json', rows)
                    print(row, flush=True)
    finally:
        try:
            agent.close()
        finally:
            worker.close()


if __name__ == '__main__':
    main()

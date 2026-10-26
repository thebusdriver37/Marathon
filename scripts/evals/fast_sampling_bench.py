#!/usr/bin/env python3
"""Matched synthetic prompts exercising CPU sampling with a dormant tool grammar."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import urllib.error

from agent_wait_profile import ProfileWorker
from draft_confidence_study import TASKS, metrics
from draft_matrix import reference_text
from draft_runtime_study import dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sampler-preload', type=Path)
    p.add_argument('--contexts', type=int, nargs='+', default=[8192, 32768])
    p.add_argument('--tasks', nargs='+', default=['cache', 'cancellation_explanation', 'weekend_letter'])
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--tokens', type=int, default=512)
    p.add_argument('--temperature', type=float, default=.7)
    p.add_argument('--top-k', type=int, default=20)
    args = p.parse_args()
    args.nsys = None
    worker = ProfileWorker(args.output, args)
    def interrupted(*unused):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    rows = []
    try:
        worker.launch()
        def tokenize(text):
            return worker.http('/tokenize', dict(content=text, add_special=False, parse_special=True))['tokens']
        prefix_start = tokenize('<|im_start|>system\nUse this synthetic reference when relevant.\n')
        reference = tokenize(reference_text())
        ending = '<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n'
        for context in args.contexts:
            assert len(prefix_start) < context < len(prefix_start) + len(reference)
            prefix = prefix_start + reference[:context-len(prefix_start)]
            for case in args.tasks:
                suffix = tokenize('<|im_end|>\n<|im_start|>user\n' + TASKS[case][1] + ending)
                body = dict(prompt=prefix+suffix, n_predict=args.tokens, temperature=args.temperature,
                    top_k=args.top_k, top_p=.95, ignore_eos=True, cache_prompt=True, return_tokens=True, id_slot=0,
                    grammar='root ::= "__marathon_unused_trigger_5397__"', grammar_lazy=True,
                    grammar_triggers=[{'type':1,'value':'__marathon_unused_trigger_5397__'}])
                for repeat in range(args.repeats):
                    body['seed'] = 81200 + repeat
                    worker.http('/completion', dict(body, n_predict=32))
                    before = metrics(worker)
                    start = time.perf_counter()
                    response = worker.http('/completion', body)
                    elapsed = time.perf_counter() - start
                    after = metrics(worker)
                    if response.get('truncated') or response['timings']['predicted_n'] != args.tokens:
                        raise RuntimeError('Incomplete fixed-work sample')
                    row = dict(context=context, case=case, repeat=repeat, seed=body['seed'],
                        input_tokens=len(body['prompt']), timings=response['timings'], wall_s=elapsed,
                        token_hash=hashlib.sha256(json.dumps(response.get('tokens')).encode()).hexdigest(),
                        counters={k:after[k]-v for k,v in before.items() if k.endswith('_total')})
                    rows.append(row)
                    dump(worker.out / f'{context}-{case}-{repeat}.json', response)
                    dump(worker.out / 'measurements.json', rows)
                    print(json.dumps(row), flush=True)
    except urllib.error.HTTPError as error:
        dump(worker.out / 'http-error.json', dict(status=error.code, body=error.read().decode()))
        raise
    finally:
        worker.close()


if __name__ == '__main__':
    main()

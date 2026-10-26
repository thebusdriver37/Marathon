#!/usr/bin/env python3
"""Synthetic draft-width screen on an exclusively owned disposable server.

Only reserved loopback diagnostic ports are accepted. This changes the server's
live prompt cache. Never use a production worker or restore existing snapshots.
Fixed-length outputs measure decode cost, not task quality; run independent
quality checks before promoting any setting.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', choices=['http://127.0.0.1:19979', 'http://127.0.0.1:19998'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--widths', type=int, nargs='+', default=[0, 2, 4, 6])
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--tokens', type=int, default=384)
    p.add_argument('--padding-records', type=int, default=0)
    a = p.parse_args()
    if a.rounds < 1 or a.tokens < 1 or a.padding_records < 0 or any(w < 0 or w > 31 for w in a.widths):
        p.error('Invalid rounds, tokens, padding, or widths')
    a.output.mkdir(parents=True, exist_ok=False)
    def request(path, body):
        req = urllib.request.Request(a.base_url + path, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=900) as response:
            return json.load(response)
    padding = ''.join(f'Archive {i:05d}: warehouse=blue; version=2; checksum=entry-{i:05d}.\n'
                      for i in range(a.padding_records))
    cases = {
        'code': 'Implement a Python TTL LRU cache with an injected monotonic clock, capacity validation, lazy expiration, get, put, and delete. Include unit tests covering expiration boundaries and LRU ordering. Return code only.',
        'explanation': 'Explain how asynchronous Python cancellation works, including task groups, cleanup, timeouts, and common bugs. Use detailed examples and practical advice.',
        'json': 'Return a JSON array of 80 synthetic build jobs. Each object has id, name, dependencies, retries, and timeout_seconds. Invent realistic nonrepeating names and valid acyclic dependencies. Output JSON only.',
    }
    protocol = {'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'widths': a.widths, 'rounds': a.rounds, 'tokens': a.tokens,
                'padding_records': a.padding_records, 'cases': cases,
                'sampling': {'temperature': 0, 'seed': 424242, 'ignore_eos': True},
                'privacy': 'New synthetic fixtures only',
                'scope': 'Warm-prefix fixed-length decode screen; output equality and quality are separate checks'}
    (a.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    rows = []
    rng = random.Random(424242)
    for case, instruction in cases.items():
        body = {'messages': [{'role': 'user', 'content': padding + '\n' + instruction}],
                'add_generation_prompt': True, 'chat_template_kwargs': {'enable_thinking': False}}
        prompt = request('/apply-template', body)['prompt']
        tokens = request('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
        base = {'prompt': tokens, 'n_predict': a.tokens, 'temperature': 0, 'seed': 424242,
                'ignore_eos': True, 'cache_prompt': True, 'return_tokens': True, 'id_slot': 0}
        # Equal warmup for each path; measured orders rotate within each case.
        for width in a.widths:
            request('/completion', dict(base, n_predict=32, **{'speculative.n_max': width}))
        order = list(a.widths)
        rng.shuffle(order)
        for repeat in range(a.rounds):
            for width in order[repeat % len(order):] + order[:repeat % len(order)]:
                started = time.perf_counter()
                data = request('/completion', dict(base, **{'speculative.n_max': width}))
                if data.get('truncated') or data.get('timings', {}).get('predicted_n') != a.tokens:
                    raise RuntimeError('Request was truncated or did not generate the fixed token budget')
                row = {'case': case, 'repeat': repeat, 'width': width,
                       'wall_ms': (time.perf_counter() - started) * 1000,
                       'input_tokens': len(tokens), 'timings': data.get('timings'),
                       'tokens_predicted': data.get('tokens_predicted'),
                       'truncated': data.get('truncated'),
                       'token_hash': hashlib.sha256(json.dumps(data.get('tokens')).encode()).hexdigest()}
                rows.append(row)
                (a.output / f'{case}-{repeat}-{width}.json').write_text(json.dumps(data) + '\n')
                with (a.output / 'results.jsonl').open('a') as handle:
                    handle.write(json.dumps(row) + '\n')
                print(json.dumps(row), flush=True)
    summary = []
    for case in cases:
        for width in a.widths:
            matched = [r for r in rows if r['case'] == case and r['width'] == width]
            summary.append({'case': case, 'width': width,
                'median_decode_tps': statistics.median(r['timings']['predicted_per_second'] for r in matched),
                'median_wall_ms': statistics.median(r['wall_ms'] for r in matched),
                'repeat_token_hashes': len({r['token_hash'] for r in matched})})
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Independent synthetic quality screen for an exclusively owned scratch worker.

Reuses the exact JSON/tool checks and sandboxed 304-case interval checker from
speculation_quality_cases. No generated code executes outside that sandbox.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from speculation_quality_cases import cases, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', choices=['http://127.0.0.1:19979', 'http://127.0.0.1:19998'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--widths', type=int, nargs='+', required=True)
    a = p.parse_args()
    if not a.widths or any(w < 0 or w > 31 for w in a.widths):
        p.error('Widths must be between 0 and 31')
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for temperature, seed in [(0, 6100), (0.7, 6101)]:
        for index, case in enumerate(cases()):
            order = a.widths if index % 2 == 0 else a.widths[::-1]
            for width in order:
                body = {'model': 'synthetic-draft-screen', 'messages': [{'role': 'user', 'content': case['prompt']}],
                        'max_tokens': 1536, 'temperature': temperature, 'seed': seed,
                        'top_p': 0.95, 'cache_prompt': False, 'speculative.n_max': width,
                        'chat_template_kwargs': {'enable_thinking': False}}
                if 'tools' in case:
                    body.update(tools=case['tools'], tool_choice='required')
                stem = f"{case['id']}-{seed}-{width}"
                (a.output / f'{stem}-request.json').write_text(json.dumps(body) + '\n')
                started = time.perf_counter()
                row = {'case': case['id'], 'temperature': temperature, 'seed': seed, 'width': width}
                request = urllib.request.Request(a.base_url + '/v1/chat/completions',
                    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
                try:
                    with urllib.request.urlopen(request, timeout=900) as response:
                        data = json.load(response)
                    (a.output / f'{stem}-response.json').write_text(json.dumps(data) + '\n')
                    choice = data['choices'][0]
                    row.update(passed=check(case, choice['message']), finish_reason=choice['finish_reason'],
                               timings=data.get('timings'), usage=data.get('usage'))
                except urllib.error.HTTPError as error:
                    row.update(passed=False, error_status=error.code, error=error.read().decode())
                row['wall_ms'] = (time.perf_counter() - started) * 1000
                rows.append(row)
                (a.output / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

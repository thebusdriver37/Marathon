#!/usr/bin/env python3
"""Summarize paired fixed-work measurements, including every regression.

Aggregate speedup = baseline total median decode time / candidate total median
decode time - 1. This weights each task/context equally in generated token count.
Token equality is a diagnostic, never a quality score or inclusion criterion.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

CODE = {'cache', 'topological_sort', 'csv_import', 'async_map', 'atomic_file', 'token_bucket'}


def compare(baseline, candidate):
    sources = [Path(baseline), Path(candidate)]
    protocols = [json.loads((p / 'matrix-protocol.json').read_text()) for p in sources]
    for key in ('tasks', 'contexts', 'repeats', 'output_tokens', 'widths', 'seed',
                'temperature', 'ignore_eos', 'reference_sha256'):
        if protocols[0][key] != protocols[1][key]:
            raise ValueError(f'Protocol mismatch: {key}')
    if protocols[0]['widths']:
        raise ValueError('Use separate profiles for this paired summary')
    data = [json.loads((p / 'matrix-results.json').read_text()) for p in sources]
    expected = {(context, task) for context in protocols[0]['contexts'] for task in protocols[0]['tasks']}
    rows = []
    for context, task in sorted(expected):
        pair = [[r for r in group if r['context'] == context and r['case'] == task] for group in data]
        for samples in pair:
            if len(samples) != protocols[0]['repeats'] or {r['repeat'] for r in samples} != set(range(protocols[0]['repeats'])):
                raise ValueError(f'Incomplete or duplicate samples: {context}/{task}')
            if any(r['timings']['predicted_n'] != protocols[0]['output_tokens'] for r in samples):
                raise ValueError('Inconsistent output budget')
        decode = [median(r['timings']['predicted_ms'] for r in group) for group in pair]
        wall = [median(r['wall_ms'] for r in group) for group in pair]
        rows.append(dict(context=context, task=task, coding=task in CODE,
                         baseline_decode_ms=decode[0], candidate_decode_ms=decode[1],
                         baseline_wall_ms=wall[0], candidate_wall_ms=wall[1],
                         decode_speedup_percent=(decode[0] / decode[1] - 1) * 100,
                         wall_reduction_percent=(1 - wall[1] / wall[0]) * 100,
                         identical_tokens={r['token_hash'] for r in pair[0]} == {r['token_hash'] for r in pair[1]}))
    if any(len(group) != len(expected) * protocols[0]['repeats'] for group in data):
        raise ValueError('Unexpected samples outside protocol')

    def summarize(selected):
        b = sum(r['baseline_decode_ms'] for r in selected)
        c = sum(r['candidate_decode_ms'] for r in selected)
        bw = sum(r['baseline_wall_ms'] for r in selected)
        cw = sum(r['candidate_wall_ms'] for r in selected)
        return dict(task_contexts=len(selected), decode_speedup_percent=(b / c - 1) * 100,
                    decode_time_reduction_percent=(1 - c / b) * 100,
                    wall_time_reduction_percent=(1 - cw / bw) * 100,
                    faster=sum(r['decode_speedup_percent'] > 0 for r in selected),
                    identical_tokens=sum(r['identical_tokens'] for r in selected),
                    worst_decode_speedup_percent=min(r['decode_speedup_percent'] for r in selected))
    groups = {'all': summarize(rows), 'coding': summarize([r for r in rows if r['coding']])}
    for context in protocols[0]['contexts']:
        groups[str(context)] = summarize([r for r in rows if r['context'] == context])
    return dict(scope=protocols[0]['scope'], samples_per_profile=len(data[0]),
                output_tokens=protocols[0]['output_tokens'], profiles=[p['profile'] for p in protocols],
                sources=[dict(path=str(p), results_sha256=hashlib.sha256((p / 'matrix-results.json').read_bytes()).hexdigest()) for p in sources],
                groups=groups, cases=rows,
                limitations=['Synthetic warm-prefix throughput, not production task latency.',
                             'Two repeats per task in the initial run; no population confidence claim.',
                             'Different tokens remain included; quality requires independent grading.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['groups'], indent=2))


if __name__ == '__main__':
    main()

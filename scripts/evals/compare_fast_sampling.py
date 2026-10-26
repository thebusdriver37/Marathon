#!/usr/bin/env python3
"""Compare every matched fixed-work cell, including changed output tokens."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import mean, median


def compare(baselines, candidates):
    runs = []
    for path in baselines + candidates:
        values = json.loads((path / 'measurements.json').read_text())
        index = {(r['context'], r['case'], r['repeat']): r for r in values}
        if len(index) != len(values):
            raise ValueError('Duplicate benchmark cell')
        runs.append(index)
    expected = set(runs[0])
    if not expected or any(set(r) != expected for r in runs):
        raise ValueError('Missing or unmatched benchmark cells')
    pairs = []
    grouped = {}
    for key in sorted(expected):
        records = [r[key] for r in runs]
        if len({(r['seed'], r['input_tokens'], r['timings']['predicted_n']) for r in records}) != 1:
            raise ValueError('Unmatched seed, input size or generated token count')
        a = mean(r['timings']['predicted_ms'] for r in records[:len(baselines)])
        b = mean(r['timings']['predicted_ms'] for r in records[len(baselines):])
        ratio = a / b
        grouped.setdefault(key[:2], []).append(math.log(ratio))
        pairs.append(dict(context=key[0], case=key[1], repeat=key[2], baseline_decode_ms=a,
            candidate_decode_ms=b, throughput_change_percent=100*(ratio-1),
            all_token_hashes_equal=len({r['token_hash'] for r in records}) == 1,
            all_draft_counts_equal=len({(r['timings'].get('draft_n'), r['timings'].get('draft_n_accepted')) for r in records}) == 1))
    clusters = [mean(v) for v in grouped.values()]
    rng = random.Random(76383)
    resamples = sorted(100*math.expm1(mean(rng.choices(clusters, k=len(clusters)))) for _ in range(10000))
    return dict(cells=pairs, summary=dict(
        geometric_throughput_change_percent=100*math.expm1(mean(clusters)),
        median_cell_throughput_change_percent=median(r['throughput_change_percent'] for r in pairs),
        aggregate_decode_time_reduction_percent=100*(1-sum(r['candidate_decode_ms'] for r in pairs)/sum(r['baseline_decode_ms'] for r in pairs)),
        improved_cells=sum(r['throughput_change_percent'] > 0 for r in pairs), cells=len(pairs),
        identical_output_cells=sum(r['all_token_hashes_equal'] for r in pairs),
        exploratory_cluster_bootstrap_95_percent=[resamples[249], resamples[9749]],
        clusters=len(clusters), repetitions_per_profile=[len(baselines), len(candidates)]),
        limitations=['All cells are included regardless of output equality.',
                     'Bootstrap resamples context/task clusters; this small synthetic set cannot establish production-wide performance.',
                     'Token equality is diagnostic evidence only, never an acceptance criterion.'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', nargs='+', type=Path, required=True)
    p.add_argument('--candidate', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = compare(args.baseline, args.candidate)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()

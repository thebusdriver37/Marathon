#!/usr/bin/env python3
"""Matched request-level verification caps, including ordinary-prose fixtures.

Uses the production width-eight drafter and compares smaller request caps in
alternating order on one worker. This isolates verification truncation; it does
not reduce the trained draft block's compute or install a runtime controller.
"""
import argparse
import hashlib
import json
import signal
from pathlib import Path
from statistics import median

import draft_matrix
from draft_confidence_study import TASKS
from draft_runtime_study import DEPLOYED_IMAGE, ScratchWorker, dump


def summarize(root):
    protocol = json.loads((root / 'matrix-protocol.json').read_text())
    rows = json.loads((root / 'matrix-results.json').read_text())
    expected = {(c, t, w, r) for c in protocol['contexts'] for t in protocol['tasks']
                for w in protocol['widths'] for r in range(protocol['repeats'])}
    actual = {(r['context'], r['case'], r['width'], r['repeat']) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or duplicate measurements')
    if any(r['timings']['predicted_n'] != protocol['output_tokens'] for r in rows):
        raise ValueError('Inconsistent output budget')
    def aggregate(cells):
        return dict(cells=len(cells), decode_speedup_percent=(
            sum(r['baseline_ms'] for r in cells) / sum(r['candidate_ms'] for r in cells) - 1) * 100,
            wall_time_reduction_percent=(1 - sum(r['candidate_wall_ms'] for r in cells) /
                                        sum(r['baseline_wall_ms'] for r in cells)) * 100,
            faster=sum(r['speedup_percent'] > 0 for r in cells),
            worst_speedup_percent=min(r['speedup_percent'] for r in cells))
    reports = []
    for width in protocol['widths']:
        if width == 8:
            continue
        cells = []
        for context in protocol['contexts']:
            for case in protocol['tasks']:
                samples = [[r for r in rows if r['context'] == context and r['case'] == case and r['width'] == w]
                           for w in (8, width)]
                decode = [median(r['timings']['predicted_ms'] for r in group) for group in samples]
                wall = [median(r['wall_ms'] for r in group) for group in samples]
                cells.append(dict(context=context, case=case, category=TASKS[case][0],
                                  baseline_ms=decode[0], candidate_ms=decode[1],
                                  baseline_wall_ms=wall[0], candidate_wall_ms=wall[1],
                                  speedup_percent=(decode[0] / decode[1] - 1) * 100,
                                  identical_tokens={r['token_hash'] for r in samples[0]} ==
                                                   {r['token_hash'] for r in samples[1]}))
        groups = {'all': aggregate(cells)}
        for category in sorted({r['category'] for r in cells}):
            groups[category] = aggregate([r for r in cells if r['category'] == category])
        for context in protocol['contexts']:
            groups[str(context)] = aggregate([r for r in cells if r['context'] == context])
        reports.append(dict(width=width, groups=groups, cells=cells))
    return dict(comparisons=reports, protocol=protocol, limitations=[
        'Draft compute remains width eight; only request verification caps change.',
        'Fixed-token throughput is not completed-task quality or latency.',
        'All task/context regressions and differing tokens remain included.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contexts', type=int, nargs='+', default=[8192, 32768, 98304])
    parser.add_argument('--widths', type=int, nargs='+', default=[4, 6, 8])
    parser.add_argument('--tasks', nargs='+', choices=list(TASKS), default=list(TASKS))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=384)
    args = parser.parse_args()
    if (8 not in args.widths or any(not 1 <= w <= 8 for w in args.widths) or
        len(set(args.widths)) != len(args.widths) or args.repeats < 1 or
        not 32 <= args.tokens <= 4096 or
        any(c < 1024 or c + args.tokens + 512 >= 196000 for c in args.contexts)):
        parser.error('Invalid widths, contexts, repeats, or token budget')
    draft_matrix.TASKS = {name: TASKS[name][1] for name in args.tasks}
    profile = dict(depth=8, ubatch=256, context=196000, draft_ubatch=64, draft_p_min=0)
    worker = ScratchWorker(args.output, profile, image=DEPLOYED_IMAGE)
    def interrupt(*unused):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    try:
        worker.launch()
        dump(worker.out / 'width-protocol.json', dict(
            widths=args.widths, categories={name: TASKS[name][0] for name in args.tasks},
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            scope=__doc__, system_prompt='Existing draft_matrix software-engineer system prompt',
            quality='Fixed-token throughput only; different tokens are retained'))
        draft_matrix.run_matrix(worker, contexts=args.contexts, repeats=args.repeats,
                                count=args.tokens, widths=args.widths,
                                scope='Warm-prefix fixed-token verification-cap comparison; all named tasks included, categorized in width-protocol.json.')
        dump(worker.out / 'summary.json', summarize(worker.out))
    finally:
        worker.close()


if __name__ == '__main__':
    main()

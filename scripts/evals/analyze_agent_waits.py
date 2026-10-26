#!/usr/bin/env python3
"""Attribute isolated synthetic task time without double-counting overlaps."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sqlite3


def merged(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if hi < lo:
            raise ValueError('Reversed interval')
        if hi == lo:
            continue
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def duration(intervals):
    return sum(hi - lo for lo, hi in merged(intervals))


def intersection(a, b):
    a, b = merged(a), merged(b)
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            result.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return result


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def cpu_samples(db, requests, gpu, graph_spans):
    """Describe sampled CPU execution; sample shares are not wall-time savings."""
    def membership(spans):
        spans = merged(spans)
        starts = [a for a, b in spans]
        def contains(point):
            index = bisect_right(starts, point) - 1
            return index >= 0 and point < spans[index][1]
        return contains
    in_request, gpu_busy = membership(requests), membership(gpu)
    in_envelope = membership(gpu + graph_spans)
    samples = {}
    for sid, timestamp in db.execute('SELECT id,start FROM COMPOSITE_EVENTS WHERE threadState=1'):
        if in_request(timestamp):
            samples[sid] = (not gpu_busy(timestamp), not in_envelope(timestamp))
    modules = [Counter(), Counter(), Counter()]
    functions = [Counter(), Counter(), Counter()]
    sampler_ids, grammar_ids, broken_ids, stack_ids = set(), set(), set(), set()
    for sid, depth, symbol, module in db.execute(
            'SELECT f.id,stackDepth,s.value,m.value FROM SAMPLING_CALLCHAINS f '
            'JOIN StringIds s ON f.symbol=s.id JOIN StringIds m ON f.module=m.id'):
        if sid not in samples:
            continue
        stack_ids.add(sid)
        if 'common_sampler_sample' in symbol:
            sampler_ids.add(sid)
        if 'grammar' in symbol.lower():
            grammar_ids.add(sid)
        if 'Broken backtraces' in symbol:
            broken_ids.add(sid)
        if depth != 0:
            continue
        for index, include in enumerate((True, *samples[sid])):
            if include:
                modules[index][module] += 1
                if not symbol.startswith('0x'):
                    functions[index][symbol] += 1
    result = {}
    for index, name in enumerate(('all_request_samples', 'gpu_uncovered_samples', 'outside_graph_envelopes_samples')):
        selected = {sid for sid, flags in samples.items() if index == 0 or flags[index - 1]}
        result[name] = dict(samples=len(selected), samples_with_backtrace=len(selected & stack_ids),
            broken_backtrace_samples=len(selected & broken_ids),
            inclusive_sampler_samples=len(selected & sampler_ids),
            inclusive_grammar_samples=len(selected & grammar_ids),
            top_leaf_modules=modules[index].most_common(12),
            top_named_leaf_functions=functions[index].most_common(15))
    result['caveats'] = [
        'CPU sample shares describe sampled execution, not elapsed wall time or proven recoverable delays.',
        'Only available backtraces identify inclusive functions; broken or missing stacks limit attribution.',
        'Nsight instrumentation executes within the sampled target and contributes overhead.',
        'Node-mode graph envelopes are reconstructed from kernels sharing a graph launch correlation ID.',
    ]
    return result


def trace_analysis(path, phases):
    """Use capture-relative nanoseconds, unioning streams to avoid double counts.

    Graph envelopes include gaps between their nodes. Their coverage is an upper
    bound on actual GPU activity; node tracing is required to measure those gaps.
    """
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    origin = db.execute('SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'ANALYSIS_DETAILS' in tables:
        trace_length = db.execute('SELECT duration FROM ANALYSIS_DETAILS').fetchone()[0]
        if any(p['start']['epoch_ns'] < origin or p['end']['epoch_ns'] > origin + trace_length
               for p in phases):
            raise ValueError('Task windows are outside this trace; verify the run and clock alignment')
    gpu = []
    counts = {}
    for kind in ('KERNEL', 'MEMCPY', 'MEMSET', 'GRAPH_TRACE'):
        table = 'CUPTI_ACTIVITY_KIND_' + kind
        spans = list(db.execute(f'SELECT start,end FROM {table}')) if table in tables else []
        counts[kind] = len(spans)
        gpu.extend(spans)
    gpu = merged(gpu)
    graph_spans = []
    if not counts['GRAPH_TRACE'] and 'graphId' in {r[1] for r in db.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}:
        graph_spans = list(db.execute('SELECT min(start),max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL '
                                     'WHERE graphId>0 GROUP BY globalPid,correlationId,graphId'))
    api = list(db.execute('SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id'))
    capture_open = {}
    captures = []
    for a, b, tid, name in db.execute('SELECT start,end,globalTid,value FROM CUPTI_ACTIVITY_KIND_RUNTIME '
                                     "JOIN StringIds ON nameId=id WHERE value LIKE 'cudaStream%Capture%' ORDER BY start"):
        if 'BeginCapture' in name:
            capture_open[tid] = b
        elif 'EndCapture' in name and tid in capture_open:
            captures.append((capture_open.pop(tid), a))
    rows = []
    for phase in phases:
        window = [(phase['start']['epoch_ns'] - origin, phase['end']['epoch_ns'] - origin)]
        requests = [(int(a * 1e9) - origin, int(b * 1e9) - origin)
                    for a, b in phase['request_intervals_epoch_s']]
        active = intersection(gpu, requests)
        sync = intersection([(a, b) for a, b, name in api if 'Synchronize' in name], requests)
        capture = intersection(captures, requests)
        launches = intersection([(a, b) for a, b, name in api if name.startswith('cudaLaunchKernel')], requests)
        envelopes = intersection(gpu + graph_spans, requests)
        api_summary = {}
        for a, b, name in api:
            clipped = intersection([(a, b)], requests)
            if clipped:
                item = api_summary.setdefault(name, dict(calls=0, summed_s=0.))
                item['calls'] += 1
                item['summed_s'] += duration(clipped) / 1e9
        row = dict(case=phase['case'], stage=phase['stage'],
            request_s=duration(requests) / 1e9,
            gpu_covered_request_s=duration(active) / 1e9,
            gpu_uncovered_request_s=(duration(requests) - duration(active)) / 1e9,
            gaps_inside_reconstructed_graphs_s=(duration(envelopes) - duration(active)) / 1e9,
            gaps_outside_graph_envelopes_s=(duration(requests) - duration(envelopes)) / 1e9,
            gpu_covered_phase_s=duration(intersection(gpu, window)) / 1e9,
            synchronization_union_s=duration(sync) / 1e9,
            synchronization_gpu_overlap_s=duration(intersection(sync, gpu)) / 1e9,
            synchronization_without_gpu_s=(duration(sync) - duration(intersection(sync, gpu))) / 1e9,
            capture_union_s=duration(capture) / 1e9,
            capture_without_gpu_s=(duration(capture) - duration(intersection(capture, gpu))) / 1e9,
            kernel_launch_union_s=duration(launches) / 1e9,
            kernel_launch_without_gpu_s=(duration(launches) - duration(intersection(launches, gpu))) / 1e9,
            top_cuda_apis=sorted((dict(name=k, **v) for k, v in api_summary.items()),
                                 key=lambda x: -x['summed_s'])[:12])
        rows.append(row)
    kernel_totals = {}
    for phase in phases:
        lo, hi = phase['start']['epoch_ns'] - origin, phase['end']['epoch_ns'] - origin
        # Summed kernel durations are descriptive, not additive wall-time savings.
        for name, count, ns in db.execute(
                'SELECT value,count(*),sum(min(end,?)-max(start,?)) FROM CUPTI_ACTIVITY_KIND_KERNEL '
                'JOIN StringIds ON shortName=id WHERE start<? AND end>? GROUP BY shortName', (hi, lo, hi, lo)):
            item = kernel_totals.setdefault(name, dict(calls=0, summed_s=0.))
            item['calls'] += count
            item['summed_s'] += ns / 1e9
    cpu = None
    if 'COMPOSITE_EVENTS' in tables:
        requests = [(int(a * 1e9) - origin, int(b * 1e9) - origin)
                    for p in phases for a, b in p['request_intervals_epoch_s']]
        cpu = cpu_samples(db, requests, gpu, graph_spans)
    db.close()
    return dict(capture_epoch_ns=origin, activity_records=counts,
                graph_envelopes_included=bool(counts['GRAPH_TRACE']), phases=rows,
                top_kernels=sorted((dict(name=k, **v) for k, v in kernel_totals.items()),
                                   key=lambda x: -x['summed_s'])[:20],
                cpu_stack_samples=cpu,
                totals={k: sum(r[k] for r in rows) for k in rows[0] if k.endswith('_s')},
                caveats=[
                    'Graph envelopes include internal node gaps; graph coverage is an upper bound on GPU activity.',
                    'Uncovered time includes CPU work, launch gaps and instrumentation; it is not automatically recoverable.',
                    'Summed API time may overlap across threads; synchronization unions and GPU overlap are deduplicated.',
                ])


def analyze(root):
    phases = json.loads((root / 'agentic-summary.json').read_text())
    events = records(root / 'router-events.jsonl')
    responses = [event['data'] for event in events if event['event'] == 'router.response.completed']
    samples = records(root / 'process-timeline.jsonl')
    result = []
    for case in phases:
        for phase in case['phases']:
            start, end = phase['start']['epoch_ns'] / 1e9, phase['end']['epoch_ns'] / 1e9
            window = [(start, end)]
            matched = [r for r in responses if start <= r['timestamp'] <= end]
            requests = intersection([(r['timestamp'] - r['request_ms'] / 1000, r['timestamp']) for r in matched], window)
            if abs(duration(requests) - sum(r['request_ms'] for r in matched) / 1000) > .002:
                raise ValueError('Time attribution requires complete, sequential requests within each phase')
            timeline = records(root / case['case'] / f"phase-{phase['stage']}-timeline.jsonl")
            raw = records(root / case['case'] / f"phase-{phase['stage']}.jsonl")
            if len(timeline) != len(raw):
                raise ValueError('Frontend event capture incomplete')
            opened = {}
            tools = []
            unpaired = 0
            for event in timeline:
                if event['item_type'] not in ('command_execution', 'file_change', 'mcp_tool_call'):
                    continue
                key = event['item_id']
                if event['event'] == 'item.started':
                    opened[key] = event['epoch_ns'] / 1e9
                elif event['event'] == 'item.completed':
                    if key in opened:
                        tools.append((opened.pop(key), event['epoch_ns'] / 1e9))
                    else:
                        unpaired += 1
            tools = intersection(tools, window)
            timings = [r['backend_timings'] for r in matched if r.get('backend_timings')]
            if len(timings) != len(matched) or not timings:
                raise ValueError('Missing backend timings for a task phase')
            prefill = sum(t['prompt_ms'] for t in timings) / 1000
            decode = sum(t['predicted_ms'] for t in timings) / 1000
            envelope = duration(requests)
            known = duration(requests + tools)
            cpu = {}
            last = None
            utilization = []
            for sample in samples:
                if start <= sample['epoch_ns'] / 1e9 <= end:
                    utilization.append(sample['gpu'].get('gpu_util_percent', 0))
                if last:
                    sample_lo, sample_hi = last['epoch_ns'] / 1e9, sample['epoch_ns'] / 1e9
                    overlap = duration(intersection([(sample_lo, sample_hi)], window))
                    if overlap:
                        weight = overlap / (sample_hi - sample_lo)
                        previous = {(p['role'], p['pid'], t['tid']): t for p in last['processes'] for t in p['threads']}
                        for process in sample['processes']:
                            role = process['role']
                            counters = cpu.setdefault(role, dict(thread_cpu_s=0., runnable_wait_s=0.))
                            for thread in process['threads']:
                                old = previous.get((role, process['pid'], thread['tid']))
                                if old:
                                    counters['thread_cpu_s'] += max(0, thread['run_ns'] - old['run_ns']) / 1e9 * weight
                                    counters['runnable_wait_s'] += max(0, thread['wait_ns'] - old['wait_ns']) / 1e9 * weight
                last = sample
            row = dict(case=case['case'], stage=phase['stage'], wall_s=phase['wall_s'],
                start=phase['start'], end=phase['end'], grade=phase['grade'],
                requests=len(matched), timed_requests=len(timings), request_union_s=envelope,
                model_prefill_s=prefill, model_decode_s=decode,
                request_other_s=envelope - prefill - decode,
                router_outside_backend_s=sum(max(0, r['request_ms'] - r['backend_ms']) for r in matched) / 1000,
                tool_union_s=duration(tools), tool_only_s=duration(tools) - duration(intersection(tools, requests)),
                outside_requests_s=phase['wall_s'] - envelope,
                unattributed_s=phase['wall_s'] - known,
                unpaired_tool_events=unpaired + len(opened), frontend_events=len(timeline),
                generated_tokens=sum(t['predicted_n'] for t in timings),
                decoded_tokens=sum(max(0, t['predicted_n'] - 1) for t in timings),
                prompt_tokens=sum(t['prompt_n'] for t in timings),
                cache_tokens=sum(t['cache_n'] for t in timings),
                max_context=max((t['prompt_n'] + t['cache_n'] for t in timings), default=0),
                cpu=cpu, mean_sampled_gpu_util_percent=sum(utilization) / len(utilization) if utilization else None,
                request_intervals_epoch_s=requests, tool_intervals_epoch_s=tools)
            result.append(row)
    totals = {key: sum(row[key] for row in result) for key in (
        'wall_s', 'requests', 'timed_requests', 'request_union_s', 'model_prefill_s', 'model_decode_s',
        'request_other_s', 'router_outside_backend_s', 'tool_union_s', 'tool_only_s',
        'outside_requests_s', 'unattributed_s', 'generated_tokens', 'decoded_tokens', 'prompt_tokens')}
    totals['decode_tokens_per_second'] = totals['decoded_tokens'] / totals['model_decode_s']
    totals['all_grades_passed'] = all(row['grade']['checks'] == row['grade']['passed_checks'] for row in result)
    return dict(phases=result, totals=totals, limitations=[
        'Only new synthetic projects, their isolated router and their worker are measured.',
        'NVML utilization is coarse telemetry, not a measure of microsecond GPU idle gaps.',
        'CPU times sum over threads and can exceed wall time; scheduling counters are sampled every 200 ms.',
        'Frontend tool boundaries are arrival observations with 10 ms polling; frontend buffering can collapse durations. Use outside_requests_s as the aggregate envelope, not tool_union_s as precise tool execution time.',
        'Unattributed time includes frontend setup, transport, tool events without paired start/end, and teardown.',
        'CUDA synchronization time can overlap GPU execution and must not be interpreted directly as avoidable delay.',
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--sqlite', type=Path, help='Nsight SQLite export from this exact run')
    args = parser.parse_args()
    result = analyze(args.root)
    if args.sqlite:
        result['cuda_trace'] = trace_analysis(args.sqlite, result['phases'])
    (args.root / 'task-timing-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['totals'], indent=2))


if __name__ == '__main__':
    main()

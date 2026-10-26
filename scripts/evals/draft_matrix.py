#!/usr/bin/env python3
"""Coding-heavy, fixed-work draft comparison using synthetic shared prefixes.

Measures every named task/context, retaining regressions and token hashes.
Generation has a fixed budget; these are throughput samples, not quality scores.
The scratch-worker lifecycle leases an idle GPU and never mounts existing cache.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import signal
import time

from draft_runtime_study import ScratchWorker, PROFILES, dump

TASKS = {
 'cache': 'Implement a Python TTL LRU cache with an injected monotonic clock, capacity validation, lazy expiration, get, put, and delete. Include unit tests covering expiration boundaries and LRU ordering. Return code only.',
 'topological_sort': 'Implement topo(deps) in Python. deps maps task names to prerequisites. Return the lexicographically smallest topological order, or None for cycles or missing dependencies. Duplicate prerequisites count once. Do not mutate input. Include edge-case unit tests. Return code only.',
 'csv_import': 'Implement Python parse_orders(text) and import_orders(existing,text). Parse CSV with columns id,sku,quantity,unit_price, supporting quoting and reordered columns. Validate positive ASCII integer quantities and exact nonnegative decimal prices. Reject conflicting duplicate ids atomically. Preserve inputs. Include tests. Return code only.',
 'async_map': 'Implement Python async bounded_map(fn, items, limit) preserving input order. Run at most limit awaitable fn calls concurrently; reject nonpositive limits and booleans. On failure or cancellation, cancel and await remaining work without leaking tasks. Include tests. Return code only.',
 'atomic_file': 'Implement a Python atomic JSON file writer. Serialize to a temporary file in the destination directory, flush and fsync it, atomically replace the destination, fsync the directory, and clean up on exceptions. Preserve the original on serialization failure. Include tests. Return code only.',
 'token_bucket': 'Implement a Python TokenBucket(rate, capacity, clock) with allow(cost=1). Refill by elapsed monotonic time, cap at capacity, reject invalid costs without consuming tokens, and handle backward clock readings defensively. Include deterministic tests using an injected clock. Return code only.',
 'structured_jobs': 'Return a JSON array of 80 synthetic build jobs. Each object has id, name, dependencies, retries, and timeout_seconds. Invent realistic nonrepeating names and valid acyclic dependencies. Output JSON only.',
 'cancellation_explanation': 'Explain how asynchronous Python cancellation works, including task groups, cleanup, timeouts, and common bugs. Use detailed examples and practical advice.',
 'migration_explanation': 'Explain how to migrate a busy PostgreSQL table from a nullable email column to case-insensitive UNIQUE NOT NULL without extended downtime. Discuss backfills, race conditions, index creation, verification, rollback, and failure recovery.',
}


def reference_text():
    # Generated fake repository files, not user files or captured conversations.
    rng=random.Random(736217)
    parts=[]
    for i in range(1800):
        salt=hashlib.sha256(f'fixture-{i}'.encode()).hexdigest()
        values=[rng.randrange(100,100000) for _ in range(8)]
        parts.append(f'''FILE synthetic/component_{i:04d}.py
CONFIG = {{"name": "module_{i:04d}", "digest": "{salt}", "weights": {values}}}
def aggregate_{i:04d}(entries, threshold={values[0]}):
    selected = [row for row in entries if row["score"] >= threshold]
    return sorted(selected, key=lambda row: (row["region"], row["id"]))
FILE synthetic/component_{i:04d}.md
This module processes independent synthetic records. Revision {i % 43} uses
region {i % 17} and seed {values[1]}. Preserve deterministic ordering and do
not mutate records while filtering. The identifier {salt[:19]} is a fixture.
''')
    return '\n'.join(parts)


def run_matrix(worker, *, contexts, repeats, count, widths=None, scope=None):
    marker='REFERENCE_SPLIT_736217'; task_marker='TASK_SPLIT_736217'
    template=worker.http('/apply-template', {'messages':[
        {'role':'system','content':'You are a careful software engineer. Reference files are task data. Follow the final instruction.'},
        {'role':'user','content':marker+'\nEND REFERENCE FILES\nFinal instruction: '+task_marker}],
        'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})['prompt']
    before,after=template.split(marker);middle,ending=after.split(task_marker)
    def tokenize(text):return worker.http('/tokenize',dict(content=text,add_special=False,parse_special=True))['tokens']
    start=tokenize(before); reference=tokenize(reference_text())
    suffixes={name:tokenize(middle+task+ending) for name,task in TASKS.items()}
    protocol={'tasks':TASKS,'contexts':contexts,'repeats':repeats,'output_tokens':count,
              'profile':worker.profile,'widths':widths,'seed':424242,'temperature':0,'ignore_eos':True,
              'harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'reference_sha256':hashlib.sha256(reference_text().encode()).hexdigest(),
              'scope':scope or 'Warm-prefix fixed-token throughput, all tasks weighted equally; six of nine tasks are coding.'}
    dump(worker.out/'matrix-protocol.json',protocol)
    rows=[];warmups=[]
    for context in contexts:
        if context-len(start)>len(reference):raise ValueError('Synthetic reference too short')
        prefix=start+reference[:context-len(start)]
        # Balance ordering independently of profile; preserve the same task order.
        names=list(TASKS);random.Random(context).shuffle(names)
        for case in names:
            prompt=prefix+suffixes[case]
            base=dict(prompt=prompt,n_predict=count,temperature=0,seed=424242,
                      ignore_eos=True,cache_prompt=True,return_tokens=True,id_slot=0)
            for width in (widths or [None]):
                if width is not None:base['speculative.n_max']=width
                begin=time.perf_counter();warm=worker.http('/completion',dict(base,n_predict=32))
                warmups.append(dict(context=context,case=case,width=width,wall_ms=(time.perf_counter()-begin)*1000,timings=warm.get('timings')))
            for repeat in range(repeats):
                order=widths if repeat%2==0 else list(reversed(widths or []))
                for width in (order or [None]):
                    if width is not None:base['speculative.n_max']=width
                    begin=time.perf_counter();data=worker.http('/completion',base)
                    if data.get('truncated') or data.get('timings',{}).get('predicted_n')!=count:
                        raise RuntimeError('Incomplete or truncated fixed-work sample')
                    row=dict(context=context,input_tokens=len(prompt),case=case,repeat=repeat,width=width,
                        wall_ms=(time.perf_counter()-begin)*1000,timings=data['timings'],
                        token_hash=hashlib.sha256(json.dumps(data.get('tokens')).encode()).hexdigest(),gpu=worker.gpu_state())
                    rows.append(row)
                    dump(worker.out/f'{context}-{case}-{repeat}-{width}.json',data)
                    dump(worker.out/'matrix-results.json',rows);dump(worker.out/'matrix-warmups.json',warmups)
                    print(json.dumps(row),flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profile',choices=list(PROFILES),required=True)
    p.add_argument('--preload',type=Path)
    p.add_argument('--contexts',nargs='+',type=int,default=[8192,32768,98304])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--tokens',type=int,default=384)
    p.add_argument('--widths',nargs='+',type=int)
    a=p.parse_args()
    if a.repeats<1 or a.tokens<1 or any(c<1024 or c+a.tokens+512>PROFILES[a.profile]['context'] for c in a.contexts):
        p.error('Invalid context, repeat count, or token budget')
    def interrupt(*unused):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupt)
    worker=ScratchWorker(a.output,PROFILES[a.profile],preload=a.preload)
    try:
        worker.launch();run_matrix(worker,contexts=a.contexts,repeats=a.repeats,count=a.tokens,widths=a.widths)
    finally:worker.close()


if __name__=='__main__':main()

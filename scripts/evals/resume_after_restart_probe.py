#!/usr/bin/env python3
"""Resume a long thread after an app-server restart, the way Codex does it.

Synthetic prompts only. The failing sequence from 2026-11-22, for any engine:

  phase build   router A: a new long thread (about --tokens tokens of synthetic
                records), one more turn, then Marathon's idle checkpoint. Router A
                stops (the app-server restart). The caller then restarts the worker
                and creates OUTPUT/resume-now.
  phase resume  router B, same state and slot folders: Codex's startup warmup
                first (generate: false, only the leading context item, same
                prompt_cache_key), then immediately the full replay (every input and
                output item so far plus a new user message, no previous_response_id).

The caller owns the worker and its GPU lease. Results: OUTPUT/results.json, with
first-event time, cached tokens and the router's prepare modes per step.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import time

from aiohttp import ClientSession, ClientTimeout

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unified_cache_probe import CONTEXT, INSTRUCTIONS, TOOLS, message, records, summarize, telemetry_tail  # noqa: E402


def router_env(a, root):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MARATHON_', 'CODEX_LLAMA_'))}
    catalog = root / 'catalog.toml'
    catalog.write_text('[settings]\nmodel_root = "models"\nllama_host = "127.0.0.1"\nllama_port = 18393\n'
                       'router_host = "127.0.0.1"\nrouter_port = 18111\nhealth_timeout = 30\nstop_timeout = 10\n')
    env.update(
        MARATHON_ROUTER_TOKEN=secrets.token_urlsafe(32), MARATHON_CATALOG=str(catalog),
        MARATHON_USER_CATALOG=str(root / 'user-catalog.toml'),
        MARATHON_BACKEND_CACHE_ID='resume-after-restart-probe-' + a.engine,
        MARATHON_SLOT_SNAPSHOTS_ENABLED='1', MARATHON_SLOT_SNAPSHOT_IDLE_SECONDS=str(a.idle_seconds),
        MARATHON_SLOT_SNAPSHOT_MIN_TOKENS='4096', MARATHON_SLOT_SAVE_ROOT=str(a.slot_root or root / 'slots'),
        MARATHON_SLOT_CACHE_BUDGET_ROOT=str(a.slot_root or root / 'slots'),
        MARATHON_MAX_OUTPUT_TOKENS='256', MARATHON_RUN_LOG=str(root / 'telemetry.jsonl'),
        MARATHON_RUN_ID='resume-after-restart-probe', XDG_STATE_HOME=str(root / 'xdg-state'),
        PYTHONPATH=str(a.router_root))
    if a.engine == 'llamacpp':
        # Qwen: the custom local model, exactly as Marathon launches it (slot API on).
        (root / 'user-catalog.toml').write_text('')
        env.update(MARATHON_MODEL_PATH='/synthetic/unused.gguf', MARATHON_MODEL_SLUG=a.model,
                   MARATHON_MODEL_EXTERNAL='1', MARATHON_MODEL_TARGET=a.upstream,
                   MARATHON_MODEL_CONTEXT=str(a.context), MARATHON_MODEL_REASONING_TRANSPORT=a.transport,
                   MARATHON_BACKEND_SLOT_API='1')
    else:
        # Inkling: the user-catalog entry, as live (cache_backend only for maya).
        lines = ['[[external_models]]', f'id = "{a.model}"', f'model = "{a.upstream_model}"',
                 f'base_url = "{a.upstream}/v1"', f'context = {a.context}', f'reasoning_transport = "{a.transport}"']
        if a.engine == 'maya':
            lines.append('cache_backend = "maya"')
        (root / 'user-catalog.toml').write_text('\n'.join(lines) + '\n')
    for item in a.env:
        name, _, value = item.partition('=')
        env[name] = value
    return env


async def start_router(a, root, env, tag):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    log = (root / f'router-{tag}.log').open('w')
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(a.router_root / 'scripts/routers/codex_local_router.py'), '--port', str(port),
        '--state-dir', str(root / 'state'), '--log-dir', str(root / 'logs'), env=env, cwd=a.router_root,
        stdout=log, stderr=log)
    return process, log, f'http://127.0.0.1:{port}'


async def stop_router(process, log):
    if process.returncode is None:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 30)
        except asyncio.TimeoutError:
            process.kill()
    log.close()


async def call(client, endpoint, payload):
    started = time.monotonic()
    record, output = {}, []
    async with client.post(endpoint + '/v1/responses', json={**payload, 'stream': True}) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b'data: '):
                continue
            event = json.loads(line[6:])
            kind = event.get('type', '')
            if kind != 'response.created' and 'first_event_s' not in record:
                record['first_event_s'] = round(time.monotonic() - started, 3)
            if kind == 'response.failed':
                raise RuntimeError(json.dumps(event)[:500])
            if kind == 'response.completed':
                body = event.get('response') or {}
                output = body.get('output') or []
                usage = body.get('usage') or {}
                record['input_tokens'] = usage.get('input_tokens')
                record['cached_tokens'] = (usage.get('input_tokens_details') or {}).get('cached_tokens')
    record['total_s'] = round(time.monotonic() - started, 3)
    return record, output


async def wait_health(client, endpoint):
    for _ in range(300):
        try:
            async with client.get(endpoint + '/health') as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        await asyncio.sleep(0.1)
    raise RuntimeError('router did not start')


async def run(a):
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    key = f'resume-after-restart-{a.engine}-{secrets.token_hex(4)}'
    base = {'model': a.model, 'instructions': INSTRUCTIONS, 'tools': TOOLS, 'tool_choice': 'auto',
            'parallel_tool_calls': False, 'max_output_tokens': 256, 'temperature': 0, 'prompt_cache_key': key}
    if a.effort:
        base['reasoning'] = {'effort': a.effort}
    results, line_no, history = [], 0, []

    def note(name, record, events):
        record.update(name=name, **summarize(events))
        results.append(record)
        (root / 'results.json').write_text(json.dumps(results, indent=1))
        print(json.dumps({k: record.get(k) for k in ('name', 'first_event_s', 'total_s', 'input_tokens',
                                                     'cached_tokens', 'prepare_mode', 'starter_events',
                                                     'checkpoints')}), flush=True)

    # Phase build: router A.
    env = router_env(a, root)
    process, log, endpoint = await start_router(a, root, env, 'a')
    try:
        async with ClientSession(timeout=ClientTimeout(total=3600),
                                 headers={'Authorization': 'Bearer ' + env['MARATHON_ROUTER_TOKEN']}) as client:
            await wait_health(client, endpoint)
            first = [message(CONTEXT), message('Long synthetic thread. ' + records(31, a.tokens // 21)
                                               + 'Reply with the word READY.')]
            record, output = await call(client, endpoint, {**base, 'input': first})
            history = first + output
            line_events, line_no = telemetry_tail(root, line_no)
            note('build-first', record, line_events)
            second = [message(records(32, 40) + 'Reply with only: OK.')]
            record, output = await call(client, endpoint, {**base, 'input': history + second})
            history += second + output
            line_events, line_no = telemetry_tail(root, line_no)
            note('build-second', record, line_events)
            await asyncio.sleep(a.idle_seconds + a.idle_margin)
            line_events, line_no = telemetry_tail(root, line_no)
            note('idle-checkpoint', {}, line_events)
    finally:
        await stop_router(process, log)
    (root / 'history.json').write_text(json.dumps(history))
    print(f'WAITING for {root / "resume-now"}', flush=True)
    while not (root / 'resume-now').exists():
        await asyncio.sleep(1)

    # Phase resume: router B, same state and slot folders (a new app-server).
    env = router_env(a, root)
    process, log, endpoint = await start_router(a, root, env, 'b')
    try:
        async with ClientSession(timeout=ClientTimeout(total=3600),
                                 headers={'Authorization': 'Bearer ' + env['MARATHON_ROUTER_TOKEN']}) as client:
            await wait_health(client, endpoint)
            warm, _ = await call(client, endpoint, {**base, 'input': [message(CONTEXT)], 'generate': False})
            third = [message(records(33, 20) + 'Reply with only: RESUMED.')]
            record, _ = await call(client, endpoint, {**base, 'input': history + third})
            await asyncio.sleep(0.5)
            line_events, line_no = telemetry_tail(root, line_no)
            record['warmup_s'] = warm.get('total_s')
            note('resume', record, line_events)
    finally:
        await stop_router(process, log)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--engine', choices=('llamacpp', 'maya', 'engine'), required=True)
    p.add_argument('--upstream', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--upstream-model', default='inkling-2-mini')
    p.add_argument('--router-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--slot-root', type=Path)
    p.add_argument('--transport', default='responses')
    p.add_argument('--effort', default='')
    p.add_argument('--context', type=int, default=262144)
    p.add_argument('--tokens', type=int, default=100000, help='approximate size of the long thread')
    p.add_argument('--idle-seconds', type=int, default=20)
    p.add_argument('--idle-margin', type=int, default=40)
    p.add_argument('--env', action='append', default=[], help='extra router KEY=VALUE (production parity)')
    return p.parse_args(argv)


def main():
    asyncio.run(run(parse()))


if __name__ == '__main__':
    main()

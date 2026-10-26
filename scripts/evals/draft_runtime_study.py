#!/usr/bin/env python3
"""Guarded synthetic draft-runtime experiments on an idle Marathon GPU.

Copies the registered launch configuration, leases the matching worker, replaces
its cache with a new scratch directory, and removes only its own container.
Never reads user catalogs, credentials, conversations, or existing snapshots.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marathon_app.catalog import Backend
from marathon_app.pool import acquire_pool_worker, release_pool_worker
import yaml

IMAGE = 'sha256:8af4fa77e493f6765b7c66d4f6cbfb673e0add0919b470c11526e08d54365e04'
DEPLOYED_IMAGE = 'sha256:d7934e214a6604aa22ed564e454d8be70e3e79c9c8d40b5f46151398c396921a'
PROFILES = {
    'baseline': dict(depth=6, ubatch=256, context=196000),
    'seven': dict(depth=7, ubatch=256, context=196000),
    'eight192': dict(depth=8, ubatch=192, context=196000),
    'eight160': dict(depth=8, ubatch=160, context=196000),
    'eight128': dict(depth=8, ubatch=128, context=196000),
    'ten128': dict(depth=10, ubatch=128, context=196000),
    'twelve64': dict(depth=12, ubatch=64, context=196000),
    'eight180k': dict(depth=8, ubatch=256, context=180000),
    'sixdraft128': dict(depth=6, ubatch=256, context=196000, draft_ubatch=128),
    'eightdraft128': dict(depth=8, ubatch=256, context=196000, draft_ubatch=128),
    'eightdraft64': dict(depth=8, ubatch=256, context=196000, draft_ubatch=64),
    'tendraft64': dict(depth=10, ubatch=256, context=196000, draft_ubatch=64),
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


class ScratchWorker:
    def __init__(self, root, profile, *, gpu=3, preload=None, alias='synthetic-draft-screen', sampling=None, image=None, config=Path('/home/deforest/Documents/DEV/gpu-control/llama-swap/config.yaml')):
        self.image = image or IMAGE
        if self.image not in {IMAGE, DEPLOYED_IMAGE}:
            raise ValueError('Unqualified runtime image')
        if 'draft_p_min' in profile:
            value = profile['draft_p_min']
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Draft confidence cutoff must be finite and between zero and one')
        self.out = Path(root).resolve()
        if self.out.is_relative_to(ROOT):
            raise ValueError('Raw evidence must be outside the repository')
        self.out.mkdir(parents=True, exist_ok=False)
        self.profile, self.gpu, self.config = profile, gpu, config
        self.alias = alias
        self.sampling = sampling or {}
        if set(self.sampling) - {'seed', 'temp', 'top-p', 'top-k'}:
            raise ValueError('Unsupported sampling override')
        self.preload = Path(preload).resolve(strict=True) if preload else None
        if 'draft_ubatch' in profile and self.preload is None and self.image != DEPLOYED_IMAGE:
            raise ValueError('Draft-only microbatch experiments require --preload')
        if self.image == DEPLOYED_IMAGE and profile.get('draft_ubatch', 64) != 64 and self.preload is None:
            raise ValueError('Packaged adapter uses draft microbatch 64')
        self.original = config.read_bytes()
        self.name = f'marathon-draft-study-{gpu}'
        self.base = 'http://127.0.0.1:19979'
        self.model = f'marathon-qwen3.8-27b-uncensored-{gpu}'
        self.lease, self.owned = None, False

    def http(self, path, body=None, timeout=900):
        if self.config.read_bytes() != self.original:
            raise RuntimeError('Broker configuration changed during the experiment')
        req = urllib.request.Request(self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def launch(self):
        backend = Backend(id='llama-swap-qwen3.8-uncensored-pool', display_name='Synthetic study',
            server=None, pool_models=(self.model,), identity_config=self.config, pool_min_free_vram_mib=23500)
        self.lease, _ = acquire_pool_worker(backend, Path(f'/run/user/{os.getuid()}/marathon'), 'draft-runtime-study')
        memory = int(subprocess.check_output(['nvidia-smi', '-i', str(self.gpu),
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        if memory > 100:
            raise RuntimeError('Selected GPU is occupied; refusing a duplicate worker')
        entry = yaml.safe_load(self.original)['models'][self.model]
        command = entry['cmd'].replace('${MODEL_ID}', self.model).replace('${PORT}', '19979')
        for key, value in entry.get('macros', {}).items():
            command = command.replace('${' + key + '}', str(value))
        argv = shlex.split(command)
        if self.image not in argv or argv[:2] != ['docker', 'run']:
            raise RuntimeError('This study requires the qualified pinned runtime image')
        names = subprocess.check_output(['docker', 'ps', '-a', '--format', '{{.Names}}'], text=True).splitlines()
        if self.name in names or 'llama-swap-' + self.model in names:
            raise RuntimeError('Existing study or registered container; refusing duplicate')
        argv[argv.index('--name') + 1] = self.name
        argv[argv.index('--alias') + 1] = self.alias
        for flag, key in [('--spec-draft-n-max', 'depth'), ('--ubatch-size', 'ubatch'), ('--ctx-size', 'context')]:
            argv[argv.index(flag) + 1] = str(self.profile[key])
        if 'draft_p_min' in self.profile:
            flag = '--spec-draft-p-min'
            if flag in argv:
                argv[argv.index(flag) + 1] = str(self.profile['draft_p_min'])
            else:
                argv.extend([flag, str(self.profile['draft_p_min'])])
        for key, value in self.sampling.items():
            flag = '--' + key
            if flag in argv:
                argv[argv.index(flag) + 1] = str(value)
            else:
                argv.extend([flag, str(value)])
        slots = self.out / 'slots'; slots.mkdir()
        for i, value in enumerate(argv):
            if value.endswith(':/cache'):
                argv[i] = str(slots) + ':/cache'
        argv.remove('--rm')
        argv[2:2] = ['--detach']
        if 'draft_ubatch' in self.profile and self.preload is not None:
            argv[2:2] = ['--volume', str(self.preload) + ':/app/libdraft-ubatch.so:ro',
                '--env', 'LD_PRELOAD=/app/libdraft-ubatch.so:/app/libq8-compact.so',
                '--env', 'MARATHON_DFLASH_UBATCH=' + str(self.profile['draft_ubatch'])]
            dump(self.out / 'preload.json', dict(path=str(self.preload), sha256=hashlib.sha256(self.preload.read_bytes()).hexdigest()))
        dump(self.out / 'launch.json', argv)
        dump(self.out / 'protocol.json', dict(profile=self.profile, gpu=self.gpu, image=self.image,
            sampling=self.sampling, alias=self.alias, config_sha256=hashlib.sha256(self.original).hexdigest(),
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            gpu_state=self.gpu_state(), privacy='New synthetic fixtures only'))
        subprocess.run(argv, check=True, stdout=subprocess.DEVNULL)
        self.owned = True
        for _ in range(180):
            running = subprocess.check_output(['docker', 'inspect', '--format', '{{.State.Running}}', self.name], text=True).strip()
            if running != 'true':
                raise RuntimeError('Scratch server exited during startup; see server.log')
            try:
                if self.http('/health', timeout=2).get('status') == 'ok':
                    logs = subprocess.check_output(['docker', 'logs', self.name], stderr=subprocess.STDOUT, text=True)
                    dump(self.out / 'speculation-startup.json', [line for line in logs.splitlines()
                        if 'common_speculative_impl_draft_dflash:' in line or 'draft-ubatch:' in line])
                    if 'draft_ubatch' in self.profile or self.image == DEPLOYED_IMAGE:
                        marker = f"draft-ubatch: dflash microbatch {self.profile['ubatch']} -> {self.profile.get('draft_ubatch', 64)}; target unchanged"
                        if logs.count(marker) != 1:
                            raise RuntimeError('Draft microbatch override was not confirmed exactly once')
                    inspection = json.loads(subprocess.check_output(['docker', 'inspect', self.name], text=True))[0]
                    if inspection['Image'] != self.image or inspection['HostConfig']['DeviceRequests'][0]['DeviceIDs'] != [str(self.gpu)]:
                        raise RuntimeError('Unexpected runtime image or GPU exposure')
                    return
            except OSError:
                time.sleep(1)
        raise RuntimeError('Scratch server startup timeout')

    def gpu_state(self):
        return subprocess.check_output(['nvidia-smi', '-i', str(self.gpu),
            '--query-gpu=name,memory.used,memory.total,power.limit,power.draw,temperature.gpu,clocks.sm',
            '--format=csv,noheader,nounits'], text=True).strip()

    def close(self):
        try:
            if self.owned:
                with (self.out / 'server.log').open('w') as out:
                    subprocess.run(['docker', 'logs', self.name], stdout=out, stderr=subprocess.STDOUT)
                subprocess.run(['docker', 'stop', '--time', '30', self.name], check=True, stdout=subprocess.DEVNULL)
                subprocess.run(['docker', 'rm', self.name], check=True, stdout=subprocess.DEVNULL)
        finally:
            if self.lease is not None:
                release_pool_worker(self.lease)


def screen(worker):
    prompt = worker.http('/apply-template', {'messages': [{'role': 'user', 'content':
        'Implement Python merge_intervals(items) without mutating input. Merge closed intervals only when they overlap or share an endpoint. Include unit tests. Return code only.'}],
        'add_generation_prompt': True, 'chat_template_kwargs': {'enable_thinking': False}})['prompt']
    body = dict(prompt=prompt, n_predict=256, temperature=0, seed=424242,
                cache_prompt=True, ignore_eos=True, return_tokens=True)
    worker.http('/completion', dict(body, n_predict=32))
    rows=[]
    for repeat in range(2):
        started=time.perf_counter()
        data=worker.http('/completion', body)
        dump(worker.out/f'screen-{repeat}.json',data)
        rows.append(dict(repeat=repeat, timings=data['timings'],wall_ms=(time.perf_counter()-started)*1000,
            token_hash=hashlib.sha256(json.dumps(data.get('tokens')).encode()).hexdigest(), gpu_state=worker.gpu_state()))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--profiles', nargs='+', choices=list(PROFILES), default=['baseline', 'eight160', 'eight128'])
    p.add_argument('--preload', type=Path)
    a=p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    def interrupt(*unused): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    result=[]
    for profile in a.profiles:
        worker=ScratchWorker(a.output/profile, PROFILES[profile], preload=a.preload)
        row={'profile':profile}
        try:
            worker.launch(); row['samples']=screen(worker);row['ready']=True
        except Exception as error:
            row.update(ready=False,error=str(error))
        finally:
            worker.close()
        result.append(row);dump(a.output/'summary.json',result)
        print(json.dumps(row),flush=True)


if __name__=='__main__': main()

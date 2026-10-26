#!/usr/bin/env python3
"""Profile complete synthetic Marathon tasks without production/private state.

Reuses the isolated frontend/router and independent graders. Timelines contain
only phase/event metadata, process scheduling counters and GPU telemetry. Raw
agent output belongs exclusively to this run's new synthetic projects.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import signal
import subprocess
import threading
import time

import yaml
from draft_runtime_study import DEPLOYED_IMAGE, ScratchWorker, dump

PRODUCTION = Path('/home/deforest/Documents/DEV/gpu-control/llama-swap/config.yaml')
HARNESS = Path('/home/deforest/Documents/DEV/gpu-control/benchmarks/qwen38-short-agentic-ab.py')


def stamp():
    return dict(epoch_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                raw_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW))


def children(pid):
    result = {pid}
    pending = [pid]
    while pending:
        parent = pending.pop()
        for path in Path(f'/proc/{parent}/task').glob('*/children'):
            try:
                values = [int(x) for x in path.read_text().split()]
            except (OSError, ValueError):
                continue
            for child in values:
                if child not in result:
                    result.add(child)
                    pending.append(child)
    return result


class GPU:
    class Util(ctypes.Structure):
        _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]

    def __init__(self, index):
        self.lib = ctypes.CDLL('libnvidia-ml.so.1')
        assert self.lib.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) == 0

    def read(self):
        util = self.Util()
        power = ctypes.c_uint()
        clock = ctypes.c_uint()
        temp = ctypes.c_uint()
        values = {}
        if self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util)) == 0:
            values.update(gpu_util_percent=util.gpu, memory_util_percent=util.memory)
        if self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(power)) == 0:
            values['power_w'] = power.value / 1000
        if self.lib.nvmlDeviceGetClockInfo(self.handle, 1, ctypes.byref(clock)) == 0:
            values['sm_clock_mhz'] = clock.value
        if self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(temp)) == 0:
            values['temperature_c'] = temp.value
        return values


class Monitor:
    def __init__(self, worker, agent):
        self.worker, self.agent = worker, agent
        self.stop = threading.Event()
        self.backend = int(subprocess.check_output(['docker', 'inspect', '--format', '{{.State.Pid}}', worker.name], text=True))
        self.gpu = GPU(3)
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        with (self.worker.out / 'process-timeline.jsonl').open('w') as out:
            while not self.stop.is_set():
                groups = {'backend': self.backend}
                if self.agent.router:
                    groups['router'] = self.agent.router.pid
                if self.agent.child:
                    groups['frontend'] = self.agent.child.pid
                processes = []
                for role, root in groups.items():
                    for pid in sorted(children(root)):
                        try:
                            comm = Path(f'/proc/{pid}/comm').read_text().strip()
                            threads = []
                            for path in Path(f'/proc/{pid}/task').glob('*/schedstat'):
                                try:
                                    run, wait, slices = map(int, path.read_text().split())
                                    threads.append(dict(tid=int(path.parent.name), run_ns=run, wait_ns=wait, slices=slices))
                                except (OSError, ValueError):
                                    continue
                            processes.append(dict(role=role, pid=pid, comm=comm, threads=threads))
                        except OSError:
                            continue
                out.write(json.dumps(dict(**stamp(), gpu=self.gpu.read(), processes=processes)) + '\n')
                out.flush()
                self.stop.wait(.2)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


class ProfileWorker(ScratchWorker):
    def __init__(self, root, args):
        if args.sampler_preload and (args.nsys or not args.sampler_preload.is_file()):
            raise ValueError('Sampler A/B runs require an existing adapter and no Nsight tracing')
        self.production_bytes = PRODUCTION.read_bytes()
        self.nsys = args.nsys
        config = PRODUCTION
        if args.nsys or args.sampler_preload:
            entry = yaml.safe_load(self.production_bytes)['models']['marathon-qwen3.8-27b-uncensored-3']
            argv = shlex.split(entry['cmd'])
            if args.sampler_preload:
                index = argv.index(DEPLOYED_IMAGE)
                argv[index:index] = ['--volume', str(args.sampler_preload.resolve()) + ':/app/libfast-topk.so:ro',
                    '--env', 'LD_PRELOAD=/app/libfast-topk.so:/app/libdraft-ubatch.so:/app/libq8-compact.so']
            if args.nsys:
                argv = self.with_nsight(argv, root, args)
            config = root.with_suffix('.launch.yaml')
            if config.exists():
                raise ValueError('Choose a new launch configuration path')
            config.write_text(yaml.safe_dump({'models': {'marathon-qwen3.8-27b-uncensored-3': {**entry, 'cmd': shlex.join(argv)}}}))
        profile = dict(depth=8, ubatch=256, context=196000, draft_ubatch=64, draft_p_min=0)
        super().__init__(root, profile, image=DEPLOYED_IMAGE, config=config, alias='runtime-study',
                         sampling={'seed': 424242, 'temp': args.temperature, 'top-p': .95, 'top-k': args.top_k})

    @staticmethod
    def with_nsight(argv, root, args):
        index = argv.index(DEPLOYED_IMAGE)
        argv[index:index] = ['--volume', str(args.nsys.resolve()) + ':/nsys:ro',
            '--volume', str(root.resolve()) + ':/profile', '--env', 'LD_PRELOAD=',
            '--env', 'TMPDIR=/profile',
            '--cap-add', 'SYS_PTRACE', '--security-opt', 'seccomp=unconfined',
            '--entrypoint', '/nsys/target-linux-x64/nsys']
        if args.cpu_sampling:
            index = argv.index(DEPLOYED_IMAGE)
            argv[index:index] = ['--cap-add', 'PERFMON']
        index = argv.index(DEPLOYED_IMAGE) + 1
        sampling = ['--sample=process-tree', '--cpuctxsw=process-tree', '--backtrace=dwarf',
                    '--sampling-period=11200000'] if args.cpu_sampling else ['--sample=none', '--cpuctxsw=none']
        argv[index:index] = ['profile', *sampling, '--trace=cuda,nvtx,osrt',
            '--cuda-graph-trace=' + args.graph_trace, '--osrt-threshold=10000',
            '--env-var=LD_PRELOAD=/app/libdraft-ubatch.so:/app/libq8-compact.so',
            '--output=/profile/runtime', '--force-overwrite=false', '--wait=primary',
            '/app/llama-server']
        return argv

    def http(self, *args, **kwargs):
        if PRODUCTION.read_bytes() != self.production_bytes:
            raise RuntimeError('Production config changed during profiling')
        return super().http(*args, **kwargs)

    def close(self):
        expected_trace = bool(self.nsys and self.owned)
        try:
            if self.nsys and self.owned:
                root = int(subprocess.check_output(['docker', 'inspect', '--format', '{{.State.Pid}}', self.name], text=True))
                for pid in children(root):
                    try:
                        if Path(f'/proc/{pid}/comm').read_text().strip() != 'llama-server':
                            continue
                        status = Path(f'/proc/{pid}/status').read_text().splitlines()
                        inner_pid = next(line.split()[-1] for line in status if line.startswith('NSpid:'))
                        subprocess.run(['docker', 'exec', self.name, '/bin/sh', '-c', 'kill -INT "$1"', 'sh', inner_pid], check=True)
                    except FileNotFoundError:
                        continue
                # Kernel-level conversion can take minutes after the target exits.
                # TMPDIR is mounted so intermediate trace data survives cleanup too.
                deadline = time.monotonic() + 300
                while time.monotonic() < deadline:
                    state = subprocess.check_output(['docker', 'inspect', '--format', '{{.State.Running}}', self.name], text=True).strip()
                    if state == 'false':
                        break
                    time.sleep(.5)
        finally:
            super().close()
        if expected_trace and not (self.out / 'runtime.nsys-rep').is_file():
            raise RuntimeError('Nsight trace conversion did not complete; inspect preserved evidence and server.log')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--nsys', type=Path, help='Extracted Nsight installation root, containing target-linux-x64')
    parser.add_argument('--graph-trace', choices=['graph', 'node'], default='graph')
    parser.add_argument('--cpu-sampling', action='store_true', help='Sample only the isolated worker process tree using container PERFMON capability')
    parser.add_argument('--sampler-preload', type=Path, help='Qualified experimental CPU sampler adapter')
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--cases', nargs='+', choices=['cache', 'orders'], default=['cache', 'orders'])
    parser.add_argument('--stages', type=int, choices=[1, 2], default=2)
    parser.add_argument('--phase-timeout', type=int, default=240)
    parser.add_argument('--smoke', action='store_true', help='One synthetic inference request, no frontend')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.is_relative_to(Path(__file__).resolve().parents[2]) or args.output.exists():
        parser.error('Choose a new evidence directory outside the repository')
    if args.nsys and not (args.nsys / 'target-linux-x64/nsys').is_file():
        parser.error('Nsight binary missing')
    if args.cpu_sampling and not args.nsys:
        parser.error('--cpu-sampling requires --nsys')
    if args.sampler_preload and (args.nsys or not args.sampler_preload.is_file()):
        parser.error('Sampler A/B runs require an existing adapter and no Nsight tracing')
    spec = importlib.util.spec_from_file_location('short_agent', HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.gpu, args.context, args.tool_thinking_budget = 3, 196000, 2048
    args.label = args.output.name

    class TimedAgent(module.ShortAgent):
        def phase(self, folder, project, prompt, stage):
            begin = stamp()
            stop = threading.Event()
            source = folder / f'phase-{stage}.jsonl'
            def tail():
                with (folder / f'phase-{stage}-timeline.jsonl').open('w') as output:
                    while not source.exists() and not stop.wait(.01):
                        pass
                    if not source.exists():
                        return
                    with source.open() as stream:
                        pending = ''
                        while True:
                            line = stream.readline()
                            if not line:
                                if stop.is_set():
                                    break
                                stop.wait(.01)
                                continue
                            pending += line
                            if not pending.endswith('\n'):
                                continue
                            try:
                                event = json.loads(pending)
                                item = event.get('item') or {}
                                output.write(json.dumps(dict(**stamp(), event=event.get('type'),
                                    item_type=item.get('type'), item_id=item.get('id'),
                                    status=item.get('status'), exit_code=item.get('exit_code'))) + '\n')
                                output.flush()
                            except ValueError:
                                pass
                            pending = ''
            thread = threading.Thread(target=tail, daemon=True)
            thread.start()
            try:
                result = super().phase(folder, project, prompt, stage)
                result.update(start=begin, end=stamp())
                return result
            finally:
                stop.set()
                thread.join(timeout=5)

    worker = ProfileWorker(args.output, args)
    agent = TimedAgent(worker, args)
    monitor = None
    def interrupt(*unused):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    try:
        worker.launch()
        dump(worker.out / 'profile-protocol.json', dict(
            nsys=str(args.nsys) if args.nsys else None, graph_trace=args.graph_trace, cpu_sampling=args.cpu_sampling,
            sampler_preload_sha256=hashlib.sha256(args.sampler_preload.read_bytes()).hexdigest() if args.sampler_preload else None,
            phases=args.stages, cases=args.cases, scope=__doc__,
            production_config_sha256=hashlib.sha256(worker.production_bytes).hexdigest(),
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            benchmark_harness_sha256=hashlib.sha256(HARNESS.read_bytes()).hexdigest(),
            base_harness_sha256=hashlib.sha256(Path(module.base.__file__).read_bytes()).hexdigest(),
            frontend_sha256=hashlib.sha256(module.base.BINARY.read_bytes()).hexdigest(),
            application_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=module.base.MARATHON, text=True).strip(),
            cpu_sample_interval_s=.2, frontend_event_poll_s=.01,
            profiler_scope='Isolated worker process tree only; no system-wide traces'))
        monitor = Monitor(worker, agent)
        monitor.thread.start()
        worker.http('/completion', dict(prompt='Write the numbers 1 through 20 separated by spaces.',
                                        n_predict=64, temperature=0, cache_prompt=False))
        if args.smoke:
            start = stamp()
            result = worker.http('/completion', dict(prompt='Explain why a cache must check expiration before returning a value.',
                                                       n_predict=256, temperature=0, cache_prompt=False))
            dump(worker.out / 'smoke.json', dict(start=start, end=stamp(), response=result))
        else:
            agent.run()
    finally:
        try:
            if monitor:
                monitor.close()
            agent.close()
        finally:
            worker.close()


if __name__ == '__main__':
    main()
